from enum import Enum


class State(Enum):
    WAIT_FOR_LID = 1
    INSPECTING = 2
    RESULT = 3
    WAIT_FOR_LID_LEAVE = 4


class LidInspectionStateMachine:
    """
    Guarantees one inspection per physical lid.

    WAIT_FOR_LID
        -> trigger ROI satisfied
    INSPECTING
        -> one inspection
    RESULT
        -> display/store result
    WAIT_FOR_LID_LEAVE
        -> wait until the detected lid leaves ROI
    WAIT_FOR_LID
    """

    def __init__(self):
        self.state = State.WAIT_FOR_LID
        self.last_result = None

    def can_trigger(self):
        return self.state == State.WAIT_FOR_LID

    def trigger(self):
        if self.state == State.WAIT_FOR_LID:
            self.state = State.INSPECTING
            return True
        return False

    def set_result(self, result):
        self.last_result = result
        self.state = State.WAIT_FOR_LID_LEAVE

    def update(self, lid_triggered):
        if self.state == State.WAIT_FOR_LID_LEAVE:
            if not lid_triggered:
                self.state = State.WAIT_FOR_LID
                self.last_result = None

    def reset(self):
        self.state = State.WAIT_FOR_LID
        self.last_result = None
