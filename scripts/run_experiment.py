#!/usr/bin/env python3
"""Treina e avalia uma condição do experimento (SAC/PPO × C1–C4 × semente).

Condições:
    C1 = só direção,          sem atraso      --no-accel --train-delay off
    C2 = só direção,          atraso U{0..3}  --no-accel --train-delay random
    C3 = direção+aceleração,  sem atraso      --accel    --train-delay off
    C4 = direção+aceleração,  atraso U{0..3}  --accel    --train-delay random

Exemplos:
    # orçamento fixo (rodada de 300 mil passos)
    python scripts/run_experiment.py run --algo sac --condition C2 --seed 0 \
        --timesteps 300000 --out-dir results/exp
    # rodada longa: mínimo 1M, máximo 2M, parada por platô, checkpoint em 1M
    python scripts/run_experiment.py run --algo sac --condition C2 --seed 0 \
        --min-timesteps 1000000 --timesteps 2000000 --checkpoint-steps 1000000 \
        --out-dir results/longo/exp
    python scripts/run_experiment.py eval --run-dir results/exp/sac_C2_seed0

``run`` é o que os jobs usam. Ele confere o que já existe na pasta:
    avaliação completa e com a mesma configuração  -> pula (código 0)
    modelo completo e com a mesma configuração     -> só avalia
    estado de retomada da mesma configuração       -> continua o treino de onde parou
    nada, ou só restos de uma execução interrompida -> treina e avalia
    modelo/retomada de OUTRA configuração          -> recusa (código 3),
                                                       nunca sobrescreve
Interrompido por SIGUSR1 (aviso de fim de tempo do Slurm), salva o estado
completo em ``resume/`` e sai com código 75; rodar de novo continua o treino.
Qualquer falha termina com código diferente de 0.

Parada antecipada (só com ``--min-timesteps``): a cada ``--eval-every`` passos,
avalia ``--stop-episodes`` episódios na MESMA condição do treino (C1/C3 com
k=0, C2/C4 com atraso aleatório U{0..3}; sementes fixas) e suaviza o retorno
médio com a média móvel das ``--stop-window`` últimas avaliações. A partir de
``--min-timesteps``, para quando o melhor valor suavizado dos últimos
``--stop-patience`` passos não supera o melhor valor anterior a essa janela
em mais de ``--stop-min-rel`` (relativo). No máximo ``--timesteps`` passos.

Saída em ``<out-dir>/<algo>_<cond>_seed<s>/``:
    model.zip                       modelo SB3 final
    meta.json                       configuração, versões, tempo, passos executados,
                                    motivo da parada, histograma de k
    train_episodes.csv              um registro por episódio de treino
    learning_curve.csv              avaliações periódicas (k=0)
    stopping_curve.csv              avaliações na condição do treino e decisão de parada
    checkpoints/model_step<N>.zip   modelo em N passos (--checkpoint-steps)
    eval_episodes.csv               avaliação final: um registro por (k, episódio)
    eval_summary.csv                médias por k
    eval_step<N>_episodes.csv,
    eval_step<N>_summary.csv        mesma avaliação para o checkpoint de N passos
    resume/                         estado de retomada (apagado ao terminar o treino)
Arquivos finais são gravados num temporário e renomeados (substituição atômica).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import signal
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl_platform.envs.delay_experiment import (  # noqa: E402
    DEFAULT_TRAIN_MAX_DELAY,
    MAX_EVAL_DELAY,
    REWARD_RANGE,
    RandomActionDelayWrapper,
    make_delay_experiment_env,
)

CONDITIONS = {
    "C1": dict(accel=False, train_delay="off"),
    "C2": dict(accel=False, train_delay="random"),
    "C3": dict(accel=True, train_delay="off"),
    "C4": dict(accel=True, train_delay="random"),
}
EVAL_SEED_BASE = 1_000_000      # avaliação final: seeds 1_000_000 + episódio
CURVE_SEED_BASE = 500_000       # avaliações periódicas com k=0
STOP_SEED_BASE = 700_000        # avaliações periódicas na condição do treino (parada)
EVAL_DELAYS = list(range(MAX_EVAL_DELAY + 1))
# Mude quando o ambiente mudar de semântica: resultados de versões antigas
# deixam de ser aceitos na retomada.
ENV_VERSION = "2026-11-26-v2 (recompensa [-1.3,2], voltas por linha de largada)"
# Chaves de meta.json que precisam bater para reaproveitar um modelo.
CONFIG_KEYS = ("env_version", "algo", "condition", "seed", "accel", "train_delay", "train_max_delay",
               "traffic", "straight_length_m", "duration_s", "timesteps", "reward_range",
               "min_timesteps", "stopping", "checkpoint_steps", "sac_buffer_size")
# Valor assumido quando a chave não existe num meta.json antigo (rodada de 300 mil passos).
CONFIG_DEFAULTS = {"min_timesteps": None, "stopping": None, "checkpoint_steps": [], "sac_buffer_size": None}
EVAL_FIELDS = ["eval_delay", "episode", "seed", "return", "length", "survived", "crashed", "off_road",
               "progress_m", "laps", "lap_completed", "mean_speed"]
EXIT_FAIL, EXIT_MISMATCH, EXIT_INTERRUPTED = 1, 3, 75

# Aviso de fim de tempo (sbatch --signal=B:USR1@... repassado pelo job).
_INTERRUPT = {"requested": False}


def _on_sigusr1(signum, frame):
    _INTERRUPT["requested"] = True
    print(f"SIGUSR1 recebido ({time.strftime('%H:%M:%S')}): salvando estado no próximo passo", flush=True)


if hasattr(signal, "SIGUSR1"):
    signal.signal(signal.SIGUSR1, _on_sigusr1)


def env_kwargs(meta: dict) -> dict:
    return dict(
        accel=meta["accel"],
        traffic=meta["traffic"],
        straight_length_m=meta["straight_length_m"],
        duration_s=meta["duration_s"],
    )


# ------------------------------------------------------------ gravação atômica
def _atomic_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp")


def write_text_atomic(path: Path, text: str):
    tmp = _atomic_path(path)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_csv(path: Path, rows: list[dict], fieldnames=None):
    if not rows:
        return
    tmp = _atomic_path(path)
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames or list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def save_model_atomic(model, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp.zip")
    model.save(tmp)
    os.replace(tmp, path)


# ------------------------------------------------------------ episódios
def run_episode(model, env, seed: int) -> dict:
    obs, info = env.reset(seed=seed)
    ret, length, progress, laps, speeds = 0.0, 0, 0.0, 0, []
    crashed = off_road = False
    terminated = truncated = False
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        ret += float(reward)
        length += 1
        progress += float(info.get("progress_m", 0.0))
        laps += int(info.get("lap_crossing", 0))
        speeds.append(float(info.get("speed", np.nan)))
        crashed = crashed or bool(info.get("crashed", False))
        off_road = off_road or bool(info.get("off_road", False))
    return {
        "return": round(ret, 4),
        "length": length,
        "survived": int(truncated and not terminated),
        "crashed": int(crashed),
        "off_road": int(off_road and not crashed),
        "progress_m": round(progress, 2),
        "laps": laps,                       # cruzamentos da linha de largada (frente − trás)
        "lap_completed": int(laps >= 1),
        "mean_speed": round(float(np.nanmean(speeds)), 3) if speeds else float("nan"),
    }


def summarize(rows: list[dict], label, n_episodes: int) -> dict:
    agg = {"eval_delay": label, "n_episodes": n_episodes}
    for key in EVAL_FIELDS[3:]:
        agg[f"mean_{key}"] = round(float(np.nanmean(np.array([r[key] for r in rows], dtype=float))), 4)
    agg["std_return"] = round(float(np.std([r["return"] for r in rows])), 4)
    return agg


def evaluate(model, meta: dict, delays, n_episodes: int, seed_base: int, all_rows: list | None = None) -> list[dict]:
    summary = []
    for k in delays:
        env = make_delay_experiment_env(delay_mode="fixed", fixed_delay=k, **env_kwargs(meta))
        rows = []
        for ep in range(n_episodes):
            rows.append({"eval_delay": k, "episode": ep, "seed": seed_base + ep, **run_episode(model, env, seed_base + ep)})
        env.close()
        if all_rows is not None:
            all_rows.extend(rows)
        summary.append(summarize(rows, k, n_episodes))
    return summary


def evaluate_train_condition(model, meta: dict, n_episodes: int) -> dict:
    """Avaliação na condição do treino (critério de parada): C1/C3 com k=0,
    C2/C4 com o mesmo atraso aleatório do treino. Sementes fixas, então o
    sorteio do atraso também se repete entre avaliações."""
    env = make_delay_experiment_env(delay_mode=meta["train_delay"], max_delay=DEFAULT_TRAIN_MAX_DELAY,
                                    **env_kwargs(meta))
    rows = [run_episode(model, env, STOP_SEED_BASE + ep) for ep in range(n_episodes)]
    env.close()
    return summarize(rows, "treino", n_episodes)


def load_algo(name: str):
    from stable_baselines3 import PPO, SAC
    return {"sac": SAC, "ppo": PPO}[name]


# ------------------------------------------------------------ regra de parada
def smoothed_returns(history: list[dict], window: int) -> list[tuple[int, float]]:
    """Média móvel do retorno das ``window`` últimas avaliações: [(passo, valor)]."""
    out = []
    for i in range(window - 1, len(history)):
        vals = [h["mean_return"] for h in history[i - window + 1:i + 1]]
        out.append((int(history[i]["step"]), float(np.mean(vals))))
    return out


def stop_decision(history: list[dict], step: int, stopping: dict, min_timesteps: int) -> tuple[bool, dict]:
    """Decide se para no passo ``step`` (ver docstring do módulo). Devolve
    (parar?, detalhes para o log)."""
    smooth = smoothed_returns(history, stopping["window"])
    info = {"smoothed_return": round(smooth[-1][1], 4) if smooth and smooth[-1][0] == step else None,
            "best_before": None, "best_recent": None, "stop": 0}
    if step < min_timesteps:
        return False, info
    cut = step - stopping["patience"]
    before = [v for s, v in smooth if s <= cut]
    recent = [v for s, v in smooth if s > cut]
    if not before or not recent:
        return False, info
    best_before, best_recent = max(before), max(recent)
    info.update(best_before=round(best_before, 4), best_recent=round(best_recent, 4))
    stop = best_recent - best_before < stopping["min_rel"] * max(abs(best_before), 1.0)
    info["stop"] = int(stop)
    return stop, info


# ------------------------------------------------------------ configuração e validação
def requested_config(args) -> dict:
    cond = CONDITIONS[args.condition]
    early = args.min_timesteps is not None
    return {
        "env_version": ENV_VERSION,
        "algo": args.algo,
        "condition": args.condition,
        "seed": args.seed,
        "accel": cond["accel"],
        "train_delay": cond["train_delay"],
        "train_max_delay": DEFAULT_TRAIN_MAX_DELAY if cond["train_delay"] == "random" else 0,
        "traffic": args.traffic,
        "straight_length_m": args.straight_length_m,
        "duration_s": args.duration_s,
        "timesteps": args.timesteps,
        "reward_range": list(REWARD_RANGE),
        "min_timesteps": args.min_timesteps,
        "stopping": {
            "metric": "mean_return na condição do treino",
            "eval_every": args.eval_every,
            "episodes": args.stop_episodes,
            "window": args.stop_window,
            "patience": args.stop_patience,
            "min_rel": args.stop_min_rel,
        } if early else None,
        "checkpoint_steps": sorted(set(args.checkpoint_steps or [])),
        "sac_buffer_size": args.sac_buffer_size,
    }


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_meta(run_dir: Path) -> dict | None:
    return read_json(run_dir / "meta.json")


def config_diff(meta: dict, wanted: dict) -> list[str]:
    def got(k):
        return meta.get(k, CONFIG_DEFAULTS.get(k))
    return [f"{k}: tem {got(k)!r}, pedido {wanted[k]!r}" for k in CONFIG_KEYS if got(k) != wanted[k]]


def model_complete(run_dir: Path) -> bool:
    meta = read_meta(run_dir)
    return (run_dir / "model.zip").is_file() and meta is not None and "timesteps_executed" in meta


def _eval_files_complete(run_dir: Path, prefix: str, n_episodes: int) -> bool:
    try:
        with (run_dir / f"{prefix}_summary.csv").open(encoding="utf-8") as f:
            summary = list(csv.DictReader(f))
        with (run_dir / f"{prefix}_episodes.csv").open(encoding="utf-8") as f:
            n_rows = sum(1 for _ in csv.DictReader(f))
    except OSError:
        return False
    try:
        delays = sorted(int(r["eval_delay"]) for r in summary)
        ok_n = all(int(r["n_episodes"]) == n_episodes for r in summary)
    except (KeyError, ValueError):
        return False
    return delays == EVAL_DELAYS and ok_n and n_rows == len(EVAL_DELAYS) * n_episodes


def eval_targets(run_dir: Path, meta: dict) -> list[tuple[str, Path]]:
    """(prefixo dos CSVs, modelo) de cada avaliação final: o modelo final e
    cada checkpoint efetivamente salvo."""
    targets = [("eval", run_dir / "model.zip")]
    for step in meta.get("checkpoint_steps") or []:
        path = run_dir / "checkpoints" / f"model_step{step}.zip"
        if path.is_file():
            targets.append((f"eval_step{step}", path))
    return targets


def eval_complete(run_dir: Path, n_episodes: int) -> bool:
    """Avaliação conta como pronta só se tiver os 7 atrasos, cada um com
    n_episodes, e o CSV por episódio tiver todas as linhas, para o modelo
    final e para cada checkpoint."""
    meta = read_meta(run_dir)
    if meta is None:
        return False
    return all(_eval_files_complete(run_dir, prefix, n_episodes) for prefix, _ in eval_targets(run_dir, meta))


# ------------------------------------------------------------ treino
def _delay_wrapper(env) -> RandomActionDelayWrapper:
    e = env
    while not isinstance(e, RandomActionDelayWrapper):
        e = e.env
    return e


def train(args, run_dir: Path, resume: bool = False):
    """Treina (ou continua, com ``resume=True``). Devolve (model, meta) ao
    terminar, ou (None, None) se interrompido por SIGUSR1 com o estado salvo."""
    import torch
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor

    torch.set_num_threads(args.threads)
    run_dir.mkdir(parents=True, exist_ok=True)
    resume_dir = run_dir / "resume"
    algo_cls = load_algo(args.algo)
    cond = CONDITIONS[args.condition]

    if resume:
        state = read_json(resume_dir / "state.json")
        meta = state["meta"]
        meta["hosts"].append({"host": platform.node(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                              "from_step": state["num_timesteps"]})
    else:
        for stale in ("model.zip", "meta.json", "learning_curve.csv", "stopping_curve.csv"):
            (run_dir / stale).unlink(missing_ok=True)
        for pattern in ("eval*_summary.csv", "eval*_episodes.csv"):
            for p in run_dir.glob(pattern):
                p.unlink()
        shutil.rmtree(run_dir / "checkpoints", ignore_errors=True)
        shutil.rmtree(resume_dir, ignore_errors=True)
        state = {"num_timesteps": 0, "n_ep": 0, "next_eval": args.eval_every, "curve_rows": [],
                 "stop_rows": [], "saved_checkpoints": [], "train_wall_time_s": 0.0, "resumes": 0}
        meta = {
            **requested_config(args),
            "hyperparameters": "stable-baselines3 defaults",
            "eval_seed_base": EVAL_SEED_BASE,
            "curve_seed_base": CURVE_SEED_BASE,
            "stop_seed_base": STOP_SEED_BASE,
            "versions": {p: version(p) for p in ("highway-env", "stable-baselines3", "gymnasium", "torch", "numpy")},
            "python": platform.python_version(),
            "hosts": [{"host": platform.node(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "from_step": 0}],
        }

    train_env = Monitor(make_delay_experiment_env(
        delay_mode=cond["train_delay"], max_delay=DEFAULT_TRAIN_MAX_DELAY, **env_kwargs(meta)))
    if resume:
        model = algo_cls.load(resume_dir / "model.zip", env=train_env, device=args.device)
        if (resume_dir / "replay_buffer.pkl").is_file():
            model.load_replay_buffer(resume_dir / "replay_buffer.pkl")
        state["resumes"] += 1
        # sementes novas (mas reprodutíveis) para o trecho retomado
        model.set_random_seed(args.seed + 1000 * state["resumes"])
        _delay_wrapper(train_env).k_counts[:] = np.array(state["k_counts"], dtype=np.int64)
        print(f"Retomando {run_dir.name} em {state['num_timesteps']} passos "
              f"(retomada nº {state['resumes']})", flush=True)
    else:
        extra = {"buffer_size": args.sac_buffer_size} if (args.algo == "sac" and args.sac_buffer_size) else {}
        model = algo_cls("MlpPolicy", train_env, seed=args.seed, device=args.device, verbose=0, **extra)

    episodes_f = (run_dir / "train_episodes.csv").open("a" if resume else "w", newline="", encoding="utf-8")
    ep_writer = csv.DictWriter(episodes_f, fieldnames=["step", "episode", "return", "length", "crashed", "off_road",
                                                       "progress_m", "laps"])
    if not resume:
        ep_writer.writeheader()
    curve_rows, stop_rows = state["curve_rows"], state["stop_rows"]
    early = meta["min_timesteps"] is not None
    checkpoint_steps = [s for s in meta["checkpoint_steps"] if s not in state["saved_checkpoints"]]
    t0 = time.time()
    outcome = {"reason": "max_timesteps", "interrupted": False}

    def save_resume_state():
        resume_dir.mkdir(parents=True, exist_ok=True)
        ts = time.time()
        save_model_atomic(model, resume_dir / "model.zip")
        if hasattr(model, "replay_buffer"):
            tmp = resume_dir / ".replay_buffer.tmp.pkl"
            model.save_replay_buffer(tmp)
            os.replace(tmp, resume_dir / "replay_buffer.pkl")
        episodes_f.flush()
        st = {**state, "num_timesteps": int(model.num_timesteps), "next_eval": logger.next_eval,
              "n_ep": logger.n_ep, "curve_rows": curve_rows, "stop_rows": stop_rows,
              "train_wall_time_s": round(state["train_wall_time_s"] + time.time() - t0, 1),
              "k_counts": [int(c) for c in _delay_wrapper(train_env).k_counts],
              "config": requested_config(args), "meta": meta}
        write_text_atomic(resume_dir / "state.json", json.dumps(st, indent=1))   # por último: marca o estado completo
        print(f"[{run_dir.name}] estado salvo em {model.num_timesteps} passos ({time.time() - ts:.0f}s)", flush=True)

    class Logger(BaseCallback):
        def __init__(self):
            super().__init__()
            self.n_ep = state["n_ep"]
            self.progress, self.laps, self.off_road = 0.0, 0, False
            self.next_eval = state["next_eval"]

        def _on_step(self) -> bool:
            info = self.locals["infos"][0]
            self.progress += float(info.get("progress_m", 0.0))
            self.laps += int(info.get("lap_crossing", 0))
            self.off_road = self.off_road or bool(info.get("off_road", False))
            if self.locals["dones"][0]:
                ep = info.get("episode", {})
                ep_writer.writerow({
                    "step": self.num_timesteps, "episode": self.n_ep,
                    "return": round(float(ep.get("r", np.nan)), 4), "length": int(ep.get("l", 0)),
                    "crashed": int(bool(info.get("crashed", False))),
                    "off_road": int(self.off_road and not info.get("crashed", False)),
                    "progress_m": round(self.progress, 2), "laps": self.laps,
                })
                self.n_ep += 1
                self.progress, self.laps, self.off_road = 0.0, 0, False

            while checkpoint_steps and self.num_timesteps >= checkpoint_steps[0]:
                step = checkpoint_steps.pop(0)
                save_model_atomic(self.model, run_dir / "checkpoints" / f"model_step{step}.zip")
                state["saved_checkpoints"].append(step)
                print(f"[{run_dir.name}] checkpoint em {self.num_timesteps} passos", flush=True)

            if args.eval_every > 0 and self.num_timesteps >= self.next_eval:
                self.next_eval += args.eval_every
                elapsed = round(state["train_wall_time_s"] + time.time() - t0, 1)
                s = evaluate(self.model, meta, [0], args.curve_episodes, CURVE_SEED_BASE)[0]
                s.update(step=self.num_timesteps, wall_time_s=elapsed)
                curve_rows.append(s)
                write_csv(run_dir / "learning_curve.csv", curve_rows)
                episodes_f.flush()
                msg = (f"[{run_dir.name}] step {self.num_timesteps}: return={s['mean_return']:.1f} "
                       f"progress={s['mean_progress_m']:.0f}m laps={s['mean_laps']:.2f} "
                       f"survived={s['mean_survived']:.2f} ({elapsed:.0f}s)")
                if early:
                    st = evaluate_train_condition(self.model, meta, meta["stopping"]["episodes"])
                    st.update(step=self.num_timesteps, wall_time_s=elapsed)
                    stop_rows.append(st)
                    stop, detail = stop_decision(stop_rows, self.num_timesteps, meta["stopping"],
                                                 meta["min_timesteps"])
                    st.update(detail)
                    write_csv(run_dir / "stopping_curve.csv", stop_rows)
                    msg += f" | treino: return={st['mean_return']:.1f} suav={detail['smoothed_return']}"
                    if stop:
                        print(msg, flush=True)
                        print(f"[{run_dir.name}] PARADA por platô em {self.num_timesteps} passos "
                              f"(melhor recente {detail['best_recent']} vs anterior {detail['best_before']})",
                              flush=True)
                        outcome["reason"] = "plateau"
                        return False
                print(msg, flush=True)

            if _INTERRUPT["requested"]:
                save_resume_state()
                outcome["interrupted"] = True
                return False
            return True

    logger = Logger()
    remaining = args.timesteps - state["num_timesteps"]
    print(f"Treinando {run_dir.name}: {state['num_timesteps']} -> até {args.timesteps} passos"
          + (f" (mínimo {meta['min_timesteps']}, parada por platô)" if early else ""), flush=True)
    model.learn(total_timesteps=remaining, callback=logger, reset_num_timesteps=not resume)
    episodes_f.close()
    if outcome["interrupted"]:
        train_env.close()
        return None, None

    meta["train_wall_time_s"] = round(state["train_wall_time_s"] + time.time() - t0, 1)
    meta["timesteps_executed"] = int(model.num_timesteps)   # o PPO arredonda para múltiplos de n_steps
    meta["stop_reason"] = outcome["reason"]
    meta["resumes"] = state["resumes"]
    meta["train_k_counts"] = {str(k): int(c) for k, c in enumerate(_delay_wrapper(train_env).k_counts)}
    # Checkpoints pedidos acima do total executado não existem (o treino parou antes).
    meta["checkpoints_saved"] = sorted(state["saved_checkpoints"])
    save_model_atomic(model, run_dir / "model.zip")
    write_text_atomic(run_dir / "meta.json", json.dumps(meta, indent=2))   # meta por último: marca o fim
    shutil.rmtree(resume_dir, ignore_errors=True)
    train_env.close()
    return model, meta


# ------------------------------------------------------------ avaliação final
def run_final_eval(meta: dict, run_dir: Path, n_episodes: int, device: str, model=None):
    """Avalia o modelo final e cada checkpoint em k=0..6. Um checkpoint salvo
    no mesmo passo em que o treino terminou é o próprio modelo final: copia
    os CSVs em vez de reavaliar."""
    algo_cls = load_algo(meta["algo"])
    for prefix, path in eval_targets(run_dir, meta):
        if _eval_files_complete(run_dir, prefix, n_episodes):
            continue
        same_as_final = prefix != "eval" and int(prefix.removeprefix("eval_step")) == meta["timesteps_executed"]
        if same_as_final and _eval_files_complete(run_dir, "eval", n_episodes):
            for kind in ("episodes", "summary"):
                shutil.copyfile(run_dir / f"eval_{kind}.csv", _atomic_path(run_dir / f"{prefix}_{kind}.csv"))
                os.replace(_atomic_path(run_dir / f"{prefix}_{kind}.csv"), run_dir / f"{prefix}_{kind}.csv")
            print(f"[{run_dir.name}] {prefix}: igual ao modelo final, CSVs copiados", flush=True)
            continue
        t0 = time.time()
        m = model if (prefix == "eval" and model is not None) else algo_cls.load(path, device=device)
        rows: list[dict] = []
        summary = evaluate(m, meta, EVAL_DELAYS, n_episodes, EVAL_SEED_BASE, rows)
        for s in summary:
            s.update(algo=meta["algo"], condition=meta["condition"], seed=meta["seed"], model=path.name)
        write_csv(run_dir / f"{prefix}_episodes.csv", rows, EVAL_FIELDS)
        write_csv(run_dir / f"{prefix}_summary.csv", summary)   # por último: marca a avaliação como completa
        for s in summary:
            print(f"[{run_dir.name}] {prefix} k={s['eval_delay']}: return={s['mean_return']:.1f} "
                  f"progress={s['mean_progress_m']:.0f}m laps={s['mean_laps']:.2f} "
                  f"survived={s['mean_survived']:.2f}", flush=True)
        print(f"[{run_dir.name}] {prefix}: avaliação em {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------ comandos
def run_dir_of(args) -> Path:
    return args.out_dir / f"{args.algo}_{args.condition}_seed{args.seed}"


def _validate(args) -> str | None:
    if args.min_timesteps is not None:
        if args.eval_every <= 0:
            return "--min-timesteps exige --eval-every > 0"
        if args.min_timesteps > args.timesteps:
            return "--min-timesteps maior que --timesteps"
    return None


def cmd_run(args) -> int:
    err = _validate(args)
    if err:
        print(err, flush=True)
        return EXIT_FAIL
    import torch
    torch.set_num_threads(args.threads)
    run_dir = run_dir_of(args)
    wanted = requested_config(args)
    meta = read_meta(run_dir)
    resume_state = read_json(run_dir / "resume" / "state.json")
    model = None
    if meta is not None and model_complete(run_dir):
        diff = config_diff(meta, wanted)
        if diff:
            print(f"{run_dir.name}: RECUSADO, já existe um modelo de outra configuração "
                  f"(mova ou apague a pasta):\n  " + "\n  ".join(diff), flush=True)
            return EXIT_MISMATCH
        if eval_complete(run_dir, args.eval_episodes):
            print(f"{run_dir.name}: já concluído", flush=True)
            return 0
        print(f"{run_dir.name}: modelo pronto, avaliando", flush=True)
    elif resume_state is not None:
        diff = config_diff(resume_state["config"], wanted)
        if diff:
            print(f"{run_dir.name}: RECUSADO, o estado de retomada é de outra configuração "
                  f"(mova ou apague a pasta):\n  " + "\n  ".join(diff), flush=True)
            return EXIT_MISMATCH
        model, meta = train(args, run_dir, resume=True)
    else:
        model, meta = train(args, run_dir)
    if meta is None:
        print(f"{run_dir.name}: INTERROMPIDO com estado salvo; rode de novo para continuar", flush=True)
        return EXIT_INTERRUPTED
    run_final_eval(meta, run_dir, args.eval_episodes, args.device, model)
    return 0 if eval_complete(run_dir, args.eval_episodes) else EXIT_FAIL


def cmd_train(args) -> int:
    err = _validate(args)
    if err:
        print(err, flush=True)
        return EXIT_FAIL
    run_dir = run_dir_of(args)
    if (run_dir / "model.zip").exists() and not args.overwrite:
        print(f"{run_dir}/model.zip já existe; use --overwrite para refazer.")
        return EXIT_MISMATCH
    model, meta = train(args, run_dir)
    if meta is None:
        return EXIT_INTERRUPTED
    if not args.skip_eval:
        run_final_eval(meta, run_dir, args.eval_episodes, args.device, model)
    return 0


def cmd_eval(args) -> int:
    import torch
    torch.set_num_threads(args.threads)
    meta = read_meta(args.run_dir)
    if meta is None or not (args.run_dir / "model.zip").is_file():
        print(f"{args.run_dir}: falta model.zip ou meta.json")
        return EXIT_FAIL
    run_final_eval(meta, args.run_dir, args.eval_episodes, args.device)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--eval-episodes", type=int, default=100, help="episódios por atraso na avaliação final")
    common.add_argument("--threads", type=int, default=1, help="threads do torch")
    common.add_argument("--device", default="cpu")

    training = argparse.ArgumentParser(add_help=False)
    training.add_argument("--algo", choices=["sac", "ppo"], required=True)
    training.add_argument("--condition", choices=sorted(CONDITIONS), required=True)
    training.add_argument("--seed", type=int, required=True)
    training.add_argument("--timesteps", type=int, default=300_000, help="máximo de passos de treino")
    training.add_argument("--min-timesteps", type=int, default=None,
                          help="liga a parada por platô a partir deste nº de passos (padrão: desligada)")
    training.add_argument("--stop-episodes", type=int, default=20, help="episódios por avaliação de parada")
    training.add_argument("--stop-window", type=int, default=3, help="avaliações na média móvel")
    training.add_argument("--stop-patience", type=int, default=250_000, help="janela (passos) sem melhora")
    training.add_argument("--stop-min-rel", type=float, default=0.02, help="melhora relativa mínima")
    training.add_argument("--checkpoint-steps", type=int, nargs="*", default=[],
                          help="salva e avalia também o modelo nestes passos")
    training.add_argument("--sac-buffer-size", type=int, default=None, help=argparse.SUPPRESS)  # só para testes
    training.add_argument("--out-dir", type=Path, default=Path("results/exp"))
    training.add_argument("--traffic", default="medium", help="preset (none/light/medium/heavy/jam) ou inteiro")
    training.add_argument("--straight-length-m", type=int, default=30)
    training.add_argument("--duration-s", type=int, default=100)
    training.add_argument("--eval-every", type=int, default=50_000, help="0 desliga as avaliações periódicas")
    training.add_argument("--curve-episodes", type=int, default=10)

    r = sub.add_parser("run", parents=[common, training])
    r.set_defaults(func=cmd_run)

    t = sub.add_parser("train", parents=[common, training])
    t.add_argument("--skip-eval", action="store_true")
    t.add_argument("--overwrite", action="store_true")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("eval", parents=[common])
    e.add_argument("--run-dir", type=Path, required=True)
    e.set_defaults(func=cmd_eval)

    args = p.parse_args(argv)
    if getattr(args, "traffic", None) is not None:
        try:
            args.traffic = int(args.traffic)
        except ValueError:
            pass
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
