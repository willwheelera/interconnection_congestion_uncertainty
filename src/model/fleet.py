"""Fleet recipe: bring all out-of-service thermal units into service."""
RENEWABLE_FUELS = ("wind", "solar")


def apply_fleet_recipe(generators: dict, recipe, month: int | None = None) -> None:
    """Edit generator dicts in place: in_service -> True for non-wind/solar units
    (recipe.all_thermal_in_service); wind units -> True if recipe.all_wind_in_service; ERCOT thermal costs for `month` (1-12) if recipe.ercot_thermal_costs."""
    skip = set()
    if recipe.keep_storage_out:
        from src.cases.texas.series25_batteries import battery_keys
        skip = set(battery_keys(generators))
    for k, g in generators.items():
        if recipe.all_wind_in_service and g.get("fuel") == "wind" and k not in skip:
            g["in_service"] = True
        if g.get("fuel") in RENEWABLE_FUELS or k in skip:
            continue
        if recipe.all_thermal_in_service:
            g["in_service"] = True
    if recipe.ercot_thermal_costs:
        from src.cases.texas.series25_thermal_costs import apply_ercot_thermal_costs
        apply_ercot_thermal_costs(generators, month)
