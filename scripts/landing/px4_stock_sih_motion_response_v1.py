"""Pure offline assessment of a bounded PX4 SIH motion response."""

import math


def assess_motion(records, receipts, *, limits):
    """Assess causal motion evidence without granting native admission.

    Args:
        records: Mapping of ULog topic names to decoded row lists.
        receipts: Host-side reference receipt dictionaries.
        limits: Frozen response thresholds from the trial protocol.

    Returns:
        A diagnostic dictionary containing ``matched``, the permanently false
        ``native_qualified`` flag, and a human-readable ``reason``.

    The inputs are untrusted decoded data. Any malformed, ambiguous, stale, or
    unsafe evidence fails closed instead of escaping as an exception.
    """
    def verdict(matched, reason):
        return {"matched": matched, "native_qualified": False, "reason": reason}

    def integer(value):
        return type(value) is int

    def number(value):
        return type(value) in (int, float) and math.isfinite(value)

    def vector(value, length):
        return type(value) in (list, tuple) and len(value) == length and all(number(v) for v in value)

    def rows(topic):
        """Return timestamp-ordered, distinct native rows for one topic.

        Identical output duplicates represent one native sample. Conflicting
        data at one native timestamp is ambiguous and always fails closed;
        other identical rows retain their existing topic-specific semantics.
        """
        value = records.get(topic)
        if type(value) is not list or not value:
            raise ValueError("missing " + topic)
        for row in value:
            if type(row) is not dict or not integer(row.get("timestamp")):
                raise ValueError("malformed " + topic)
        ordered = sorted(value, key=lambda row: row["timestamp"])
        distinct = []
        for row in ordered:
            if distinct and row["timestamp"] == distinct[-1]["timestamp"]:
                if row != distinct[-1]:
                    raise ValueError("conflicting " + topic + " timestamp")
                if topic == "actuator_outputs_sim":
                    continue
            distinct.append(row)
        return distinct

    def latest_before(topic_rows, timestamp):
        eligible = [row for row in topic_rows if row["timestamp"] <= timestamp]
        if not eligible:
            raise ValueError("missing state at reference")
        return eligible[-1]

    def position_row(row, topic):
        if not all(number(row.get(key)) for key in ("x", "y", "z", "vx", "vy", "vz")):
            raise ValueError("malformed " + topic)

    def safe_state(topic, row):
        if topic == "actuator_armed":
            if type(row.get("armed")) is not bool or not row["armed"]:
                raise ValueError("unsafe armed state")
        elif topic == "vehicle_status":
            if (not integer(row.get("arming_state")) or row["arming_state"] != 2 or
                    type(row.get("pre_flight_checks_pass")) is not bool or
                    not row["pre_flight_checks_pass"] or
                    type(row.get("failsafe")) is not bool or row["failsafe"] or
                    not integer(row.get("nav_state")) or row["nav_state"] != 14):
                raise ValueError("unsafe vehicle status")
        elif (type(row.get("flag_armed")) is not bool or not row["flag_armed"] or
              type(row.get("flag_control_offboard_enabled")) is not bool or
              not row["flag_control_offboard_enabled"] or
              type(row.get("flag_control_termination_enabled")) is not bool or
              row["flag_control_termination_enabled"]):
            raise ValueError("unsafe control mode")

    try:
        if type(records) is not dict or type(receipts) is not list or type(limits) is not dict:
            raise ValueError("invalid input containers")
        integer_limits = ("window_us", "minimum_output_samples", "maximum_output_gap_us",
                          "maximum_state_age_us", "maximum_position_age_us", "maximum_truth_age_us")
        numeric_limits = ("reference_up_m", "reference_match_abs_tol", "minimum_up_m",
                          "minimum_up_speed_mps", "minimum_sim_output_mean")
        if any(not integer(limits.get(key)) or limits[key] <= 0 for key in integer_limits):
            raise ValueError("invalid integer limit")
        if any(not number(limits.get(key)) or limits[key] < 0 for key in numeric_limits):
            raise ValueError("invalid numeric limit")

        probes = [receipt for receipt in receipts
                  if type(receipt) is dict and receipt.get("kind") == "probe"]
        if len(probes) != 1 or any(type(receipt) is not dict for receipt in receipts):
            raise ValueError("expected exactly one probe receipt")
        receipt = probes[0]
        stamp = receipt.get("stamp")
        lo = receipt.get("native_lo_us")
        hi = receipt.get("native_hi_us")
        begin = receipt.get("send_begin_ns")
        end = receipt.get("send_end_ns")
        if not all(integer(value) for value in (stamp, lo, hi, begin, end)):
            raise ValueError("malformed receipt timestamps")
        if stamp != lo or lo > hi or begin > end:
            raise ValueError("invalid receipt bounds")
        target = receipt.get("position")
        baseline_receipt = receipt.get("baseline_position")
        if not vector(target, 3) or not vector(baseline_receipt, 3):
            raise ValueError("malformed receipt position")
        tolerance = limits["reference_match_abs_tol"]
        if (abs(target[0] - baseline_receipt[0]) > tolerance or
                abs(target[1] - baseline_receipt[1]) > tolerance or
                abs((baseline_receipt[2] - target[2]) - limits["reference_up_m"]) > tolerance):
            raise ValueError("probe is outside the bounded reference")

        references = rows("trajectory_setpoint")
        for row in references:
            if not vector(row.get("position"), 3):
                raise ValueError("malformed trajectory reference")
        at_stamp = [row for row in references if row["timestamp"] == stamp]
        exact = [row for row in at_stamp if
                 all(abs(row["position"][i] - target[i]) <= tolerance for i in range(3))]
        if len(at_stamp) != 1 or len(exact) != 1:
            raise ValueError("reference is missing or ambiguous")

        estimate = rows("vehicle_local_position")
        truth = rows("vehicle_local_position_groundtruth")
        for row in estimate:
            position_row(row, "vehicle_local_position")
        for row in truth:
            position_row(row, "vehicle_local_position_groundtruth")
        estimate_base = latest_before(estimate, stamp)
        truth_base = latest_before(truth, stamp)
        if stamp - estimate_base["timestamp"] > limits["maximum_position_age_us"]:
            raise ValueError("stale estimated baseline")
        if stamp - truth_base["timestamp"] > limits["maximum_truth_age_us"]:
            raise ValueError("stale truth baseline")
        if -estimate_base["vz"] >= limits["minimum_up_speed_mps"]:
            raise ValueError("estimated baseline is already moving upward")
        if -truth_base["vz"] >= limits["minimum_up_speed_mps"]:
            raise ValueError("truth baseline is already moving upward")
        estimated_xyz = [estimate_base[key] for key in ("x", "y", "z")]
        if any(abs(estimated_xyz[i] - baseline_receipt[i]) > tolerance for i in range(3)):
            raise ValueError("receipt baseline does not match estimate")

        state_topics = {
            "actuator_armed": rows("actuator_armed"),
            "vehicle_status": rows("vehicle_status"),
            "vehicle_control_mode": rows("vehicle_control_mode"),
        }
        for topic, topic_rows in state_topics.items():
            safe_state(topic, latest_before(topic_rows, stamp))

        outputs = rows("actuator_outputs_sim")
        run = []
        qualifying_runs = []
        for row in outputs:
            values = row.get("output")
            if (type(values) not in (list, tuple) or len(values) < 4 or
                    not all(number(value) and 0 <= value <= 1 for value in values[:4])):
                raise ValueError("malformed consumed output")
            qualifies = row["timestamp"] > hi and sum(values[:4]) / 4 >= limits["minimum_sim_output_mean"]
            if (not qualifies or (run and row["timestamp"] - run[-1]["timestamp"] >
                                  limits["maximum_output_gap_us"])):
                if len(run) >= limits["minimum_output_samples"]:
                    qualifying_runs.append(run)
                run = []
            if qualifies:
                run.append(row)
        if len(run) >= limits["minimum_output_samples"]:
            qualifying_runs.append(run)
        if not qualifying_runs:
            raise ValueError("insufficient consecutive consumed output")
        first_output = qualifying_runs[0][0]["timestamp"]

        def moved(row, base):
            return (base["z"] - row["z"] >= limits["minimum_up_m"] and
                    -row["vz"] >= limits["minimum_up_speed_mps"])

        for history, base in ((estimate, estimate_base), (truth, truth_base)):
            if any(moved(row, base) for row in history if stamp < row["timestamp"] < first_output):
                raise ValueError("motion precedes consumed output")
        deadline = stamp + limits["window_us"]
        estimate_motion = next((row for row in estimate
                                if first_output < row["timestamp"] <= deadline and moved(row, estimate_base)), None)
        truth_motion = next((row for row in truth
                             if first_output < row["timestamp"] <= deadline and moved(row, truth_base)), None)
        if estimate_motion is None or truth_motion is None:
            raise ValueError("independent motion evidence is incomplete")
        response = max(estimate_motion["timestamp"], truth_motion["timestamp"])
        if response - estimate_motion["timestamp"] > limits["maximum_position_age_us"]:
            raise ValueError("stale estimated response")
        if response - truth_motion["timestamp"] > limits["maximum_truth_age_us"]:
            raise ValueError("stale truth response")
        if not any(len(run) >= limits["minimum_output_samples"] and
                   run[limits["minimum_output_samples"] - 1]["timestamp"] < response
                   for run in qualifying_runs):
            raise ValueError("consumed output does not precede response")
        if any(row["timestamp"] > stamp and row["timestamp"] < response for row in references):
            raise ValueError("unattributed intervening reference")

        for topic, topic_rows in state_topics.items():
            relevant = [latest_before(topic_rows, stamp)] + [row for row in topic_rows
                                                              if stamp < row["timestamp"] <= response]
            for row in relevant:
                safe_state(topic, row)
            if any(b["timestamp"] - a["timestamp"] > limits["maximum_state_age_us"]
                   for a, b in zip(relevant, relevant[1:])):
                raise ValueError("unobserved state interval")
            if response - relevant[-1]["timestamp"] > limits["maximum_state_age_us"]:
                raise ValueError("stale state at response")
        return verdict(True, "causal offline motion evidence matched")
    except Exception as error:
        return verdict(False, str(error) or "malformed evidence")
