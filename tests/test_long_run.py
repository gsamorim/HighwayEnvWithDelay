"""Rodada longa: parada por platô, checkpoint intermediário e retomada."""
import json

import pytest


def _hist(returns, every=50_000):
    return [{"step": every * (i + 1), "mean_return": r} for i, r in enumerate(returns)]


STOPPING = {"window": 3, "patience": 250_000, "min_rel": 0.02}


def test_stop_decision_waits_for_min_timesteps():
    from scripts.run_experiment import stop_decision
    hist = _hist([100.0] * 10)                                  # 500k passos, platô perfeito
    stop, _ = stop_decision(hist, 500_000, STOPPING, min_timesteps=1_000_000)
    assert not stop


def test_stop_decision_stops_on_plateau_and_continues_while_improving():
    from scripts.run_experiment import stop_decision
    flat = _hist([100.0] * 20)                                  # 1M passos sem melhora
    stop, info = stop_decision(flat, 1_000_000, STOPPING, min_timesteps=1_000_000)
    assert stop and info["best_before"] == info["best_recent"] == 100.0

    rising = _hist([100.0 + 2.0 * i for i in range(20)])        # +2/aval.: ~10% em 250k
    stop, _ = stop_decision(rising, 1_000_000, STOPPING, min_timesteps=1_000_000)
    assert not stop

    small = _hist([100.0 + 0.1 * i for i in range(20)])         # +0,5% em 250k
    stop, _ = stop_decision(small, 1_000_000, STOPPING, min_timesteps=1_000_000)
    assert stop


def test_stop_decision_with_zero_return_uses_absolute_floor():
    from scripts.run_experiment import stop_decision
    stop, _ = stop_decision(_hist([0.0] * 20), 1_000_000, STOPPING, min_timesteps=1_000_000)
    assert stop


@pytest.mark.parametrize("algo", ["sac", "ppo"])
def test_long_run_interrupt_resume_checkpoint_and_eval(tmp_path, algo):
    import scripts.run_experiment as rx

    n = 300 if algo == "sac" else 2048                          # PPO avança de 2048 em 2048
    args = ["run", "--algo", algo, "--condition", "C4", "--seed", "0", "--out-dir", str(tmp_path),
            "--duration-s", "4", "--traffic", "0", "--eval-episodes", "1", "--curve-episodes", "1",
            "--stop-episodes", "1", "--eval-every", str(n // 3), "--stop-patience", str(n // 3),
            "--min-timesteps", str(n), "--timesteps", str(3 * n), "--checkpoint-steps", str(n),
            "--sac-buffer-size", "2000"]
    run_dir = tmp_path / f"{algo}_C4_seed0"

    rx._INTERRUPT["requested"] = True                           # simula o aviso do Slurm
    try:
        assert rx.main(args) == rx.EXIT_INTERRUPTED
    finally:
        rx._INTERRUPT["requested"] = False
    assert (run_dir / "resume" / "state.json").is_file()
    assert (run_dir / "resume" / "replay_buffer.pkl").is_file() == (algo == "sac")
    assert not (run_dir / "model.zip").exists()

    # outra configuração não pode reaproveitar o estado de retomada
    other = [a if a != str(3 * n) else str(4 * n) for a in args]
    assert rx.main(other) == rx.EXIT_MISMATCH

    assert rx.main(args) == 0                                   # retoma, treina e avalia
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["resumes"] == 1 and len(meta["hosts"]) == 2
    assert n <= meta["timesteps_executed"] <= 3 * n + (2048 if algo == "ppo" else 0)
    assert meta["stop_reason"] in ("plateau", "max_timesteps")
    assert meta["checkpoints_saved"] == [n]
    assert not (run_dir / "resume").exists()
    assert (run_dir / "checkpoints" / f"model_step{n}.zip").is_file()
    for prefix in ("eval", f"eval_step{n}"):
        assert len((run_dir / f"{prefix}_summary.csv").read_text().splitlines()) == 8
    assert (run_dir / "stopping_curve.csv").is_file()

    mtime = (run_dir / "model.zip").stat().st_mtime
    assert rx.main(args) == 0                                   # já concluído: não retreina
    assert (run_dir / "model.zip").stat().st_mtime == mtime
