"""Verifica los artefactos generados por run_pipeline.py (solo stdlib)."""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

EXPECTED_VARIANTS = (
    "RF_SMOTE",
    "RF_class_weight",
    "XGB_SMOTE",
    "XGB_scale_pos_weight",
)

EXPECTED_METRICS = (
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "auc_pr",
)

EXPECTED_FIGURES = (
    "pr_rf_smote.png",
    "pr_rf_class_weight.png",
    "pr_xgb_smote.png",
    "pr_xgb_scale_pos_weight.png",
    "confusion_best.png",
    "threshold_analysis.png",
)


def validate_metrics(metrics_path: Path) -> list[str]:
    errors: list[str] = []
    if not metrics_path.is_file():
        return [f"Falta el archivo de métricas: {metrics_path.as_posix()}"]

    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"No se pudo leer/parsear {metrics_path.as_posix()}: {exc}"]

    if not isinstance(data, dict):
        return [f"{metrics_path.as_posix()} debe contener un objeto JSON"]

    variants = data.get("variants")
    if not isinstance(variants, dict):
        errors.append("Falta la clave 'variants' o no es un objeto en metrics.json")
    else:
        for variant in EXPECTED_VARIANTS:
            if variant not in variants:
                errors.append(f"Falta la variante '{variant}' en metrics.json['variants']")
                continue
            metrics = variants[variant]
            if not isinstance(metrics, dict):
                errors.append(f"La variante '{variant}' debe ser un objeto JSON")
                continue
            for metric in EXPECTED_METRICS:
                if metric not in metrics:
                    errors.append(f"Falta la métrica '{metric}' en '{variant}'")
                    continue
                val = metrics[metric]
                if (
                    isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or not math.isfinite(val)
                    or not (0.0 <= val <= 1.0)
                ):
                    errors.append(
                        f"Métrica inválida '{variant}.{metric}': {val!r} (esperado número en [0, 1])"
                    )

    best = data.get("best")
    if best not in EXPECTED_VARIANTS:
        errors.append(
            f"Clave 'best' inválida o faltante: {best!r} (esperado una de {EXPECTED_VARIANTS})"
        )

    return errors


def validate_figures(fig_dir: Path) -> list[str]:
    errors: list[str] = []
    for filename in EXPECTED_FIGURES:
        fig_path = fig_dir / filename
        if not fig_path.is_file():
            errors.append(f"Falta la figura: {fig_path.as_posix()}")
        elif fig_path.stat().st_size <= 0:
            errors.append(f"La figura está vacía (0 bytes): {fig_path.as_posix()}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Valida metrics.json y las 6 figuras generadas por run_pipeline.py."
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Ejecuta run_pipeline.py antes de validar los resultados.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent

    if args.run:
        proc = subprocess.run(
            [sys.executable, str(repo_root / "run_pipeline.py")],
            cwd=str(repo_root),
            check=False,
        )
        if proc.returncode != 0:
            print(f"ERROR: run_pipeline.py falló con código {proc.returncode}")
            return 1

    errors = []
    errors.extend(validate_metrics(repo_root / "results" / "metrics.json"))
    errors.extend(validate_figures(repo_root / "results" / "figuras"))

    if errors:
        for err in errors:
            print(f"ERROR: {err}")
        return 1

    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
