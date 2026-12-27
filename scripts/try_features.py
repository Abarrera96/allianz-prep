from prep.data import load_policies
from prep.features import AgeTransformer

policies = load_policies("data/policies.csv")
result = AgeTransformer().fit_transform(policies)
print(result[["start_date", "birth_date", "driver_age", "car_registration_date", "car_age"]].head())
