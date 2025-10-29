import time


def log_executing(env, throttle_seconds: float = 1.0):
    """Print executing task node types and their assigned agents (throttled).

    - executing: nodes that are active and not yet finished per env._tg_condition_eval
    - throttled by `throttle_seconds` to avoid excessive logs
    """
    if env is None or getattr(env, 'tg', None) is None:
        return

    now = time.time()
    last = getattr(log_executing, "_last_print", 0.0)
    if now - last < max(0.0, float(throttle_seconds)):
        return
    log_executing._last_print = now


    active = env.tg.get_active_nodes() if env.tg else set()
    # executing nodes: active AND not finished yet
    executing = []
    for nid in sorted(active):
        try:
            if env._tg_condition_eval(nid, {'type': 'node_finished', 'node': nid}):
                continue
        except Exception:
            # if condition evaluation fails, skip filtering to avoid hiding info
            pass
        executing.append(nid)

    # print executing nodes (id and type) once per throttle interval
    items = []
    for nid in executing:
        node = env.tg.get_node(nid)
        if node is None:
            continue
        ntype = node.get('type')
        items.append(f"{nid}({ntype})")
    print(f"[TaskGraph] executing: {', '.join(items) if items else '-'}")

    # (optional) If needed, we can also print assigned counts here; kept silent to reduce noise.
