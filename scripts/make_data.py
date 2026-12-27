from pathlib import Path

import numpy as np
import pandas as pd

N = 5000
rng = np.random.default_rng(42)

start_date = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, N), unit="D")
driver_age = rng.integers(18, 80, N)
car_age = rng.integers(0, 20, N)

# Siniestro más probable en jóvenes y en Madrid
region = rng.choice(["Madrid", "Barcelona", "Valencia", "Sevilla"], N)
prob = 0.08 + 0.15 * (driver_age < 25) + 0.05 * (region == "Madrid")

policies = pd.DataFrame(
    {
        "policy_id": range(1, N + 1),
        "start_date": start_date,
        "birth_date": start_date - pd.to_timedelta(driver_age * 365.25, unit="D"),
        "car_registration_date": start_date - pd.to_timedelta(car_age * 365.25, unit="D"),
        "region": region,
        "fuel": rng.choice(["gasolina", "diesel", "electrico"], N),
        "claim": rng.random(N) < prob,
    }
)
policies["birth_date"] = policies["birth_date"].dt.normalize()
policies["car_registration_date"] = policies["car_registration_date"].dt.normalize()
policies["claim"] = policies["claim"].astype(int)

Path("data").mkdir(exist_ok=True)
policies.to_csv("data/policies.csv", index=False)
print(f"Creadas {len(policies)} pólizas. Siniestros: {policies['claim'].mean():.1%}")
