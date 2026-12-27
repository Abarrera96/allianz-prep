from prep.data import load_policies
from prep.train import build_pipeline

policies = load_policies("data/policies.csv")
pipeline = build_pipeline()
pipeline.fit(policies, policies["claim"])

new_policy = policies.head(1).copy()
print("Madrid:", pipeline.predict_proba(new_policy)[0, 1].round(3))

new_policy["region"] = "Bilbao"
print("Bilbao:", pipeline.predict_proba(new_policy)[0, 1].round(3))
