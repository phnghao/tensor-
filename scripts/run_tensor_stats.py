
from a2q.config import ConfigLoader
from a2q.model_io import load_model
from a2q.tensor_stats import (
    collect_linear_weight_stats,
    save_tensor_stats,
)

config = ConfigLoader().load()

model = load_model(config.paths.checkpoint_dir)

rows = collect_linear_weight_stats(model)

output_path = config.paths.results_dir / "tensor_stats_clean.csv"
save_tensor_stats(rows, output_path)

print("Number of Linear layers:", len(rows))
print("Saved statistics:", output_path)

print("\nFirst 5 layers:")
for row in rows[:5]:
    print(
        row["layer_name"],
        "absmax =", round(row["absmax"], 6),
        "kurtosis =", round(row["kurtosis_excess"], 6),
    )
