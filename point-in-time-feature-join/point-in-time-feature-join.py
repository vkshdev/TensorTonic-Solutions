from collections import defaultdict
def point_in_time_join(events: list, feature_rows: list, ttl: int) -> list:
    """
    Returns one dictionary per event with the feature value that was known at that time.
    """
    features = defaultdict(list)
    for row in feature_rows:
        features[row["entity_id"]].append(row)
    for entity in features:
        features[entity].sort(key=lambda x: x["timestamp"])
    result = []
    for event in events:
        entity = event["entity_id"]
        ts = event["timestamp"]
        value = None
        best_time = -1
        for row in features.get(entity, []):
            row_ts = row["timestamp"]
            if row_ts > ts:
                break
            if ts - row_ts <= ttl and row_ts > best_time:
                best_time = row_ts
                value = row["value"]
                
        result.append({
            "entity_id": entity,
            "timestamp": ts,
            "value": value})
    return result
