"""Fixed text that does not come from a model: safety precautions and the standard work order."""

# Added to every work order, whoever drafted it, so a model can never leave them out or change them.
PRECAUTIONS = [
    "Stop the machine, isolate it from power and apply lockout and tagout before any inspection.",
    "Confirm that stored energy is released and the spindle has fully stopped.",
    "Wear the protective equipment required at this machine.",
    "Refit all guards and test the interlocks before returning the machine to service.",
]


def template(facts: dict) -> dict:
    return {
        "machine_id": facts["machine_id"],
        "risk_percent": facts["risk_percent"],
        "priority": facts["minimum_priority"],
        "summary": (
            f"The failure prediction for machine {facts['machine_id']} is {facts['risk_percent']}%. "
            "This is the standard inspection. It does not take the technician's note into account."
        ),
        "likely_causes": ["Not assessed. A technician must identify the cause during the inspection."],
        "inspection_steps": [
            "Read the technician's original note before starting.",
            "Check the tool for wear, cracks or chipping, and compare its use with the replacement limit.",
            "Check the spindle and drive for unusual play, noise or heat marks.",
            "Check that cooling and lubrication are at normal levels and flowing.",
            "Compare torque, speed and temperature with the machine's normal range.",
            "Record what was found and whether the machine can return to service.",
        ],
    }
