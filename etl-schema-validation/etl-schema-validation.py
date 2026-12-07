def validate_records(records: list, schema: list) -> list:
    """
    Returns a list of result dictionaries.
    """
    # Write code here
    
    results = []
    for record_index, record in enumerate(records):
        errors = []
        for rule in schema:
            column = rule["column"]
            expected_type = rule["type"]
            nullable = rule["nullable"]

            if column not in record:
                errors.append(f"{column}: missing")
                continue
            value = record[column]
            if value is None:
                if not nullable:
                    errors.append(f"{column}: null") 
                continue
            valid_type = False
            if expected_type == "int":
                valid_type = type(value) is int
            elif expected_type == "float":
                valid_type = type(value) in (int, float)
            elif expected_type == "str":
                valid_type = type(value) is str
            if not valid_type:
                errors.append(f"{column}: expected {expected_type}, got {type(value).__name__}")
                continue
            if "min" in rule and value < rule["min"]:
                errors.append(f"{column}: out of range")
                continue
            if "max" in rule and value > rule["max"]:
                errors.append(f"{column}: out of range")
        results.append({"record_index": record_index, "is_valid": len(errors) == 0, "errors": errors,})
    return results