from prep.features import AgeTransformer


def test_calculates_driver_and_car_age(policies):
    result = AgeTransformer().fit_transform(policies)

    assert result["driver_age"].tolist() == [20, 40, 55, 22]
    assert result["car_age"].tolist() == [10, 5, 2, 15]


def test_does_not_modify_original_data(policies):
    AgeTransformer().fit_transform(policies)

    assert "driver_age" not in policies.columns
