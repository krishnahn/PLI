def final_decision(front_back, ovality_ok):
    """
    Production acceptance rule:

    FRONT + acceptable circle = GOOD
    Everything else = DEFECT
    """

    if front_back == "front" and ovality_ok:
        return "GOOD"

    return "DEFECT"
