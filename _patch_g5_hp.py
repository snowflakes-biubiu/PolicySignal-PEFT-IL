import json
from pathlib import Path

p = Path("06_generation_scale_benchmark_G5/configs/g5_matrix.json")
d = json.loads(p.read_text(encoding="utf-8"))
h = d["hyperparam_profiles"]["hp_acl_1e4_bs16"]
h["grad_accum_peft"] = 1
h["grad_accum_encoder"] = 1
p.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
print("patched", h["batch_size_peft"], h["grad_accum_peft"], h["batch_size_encoder"], h["grad_accum_encoder"])
