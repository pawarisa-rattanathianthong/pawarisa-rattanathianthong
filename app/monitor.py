import time
from datetime import datetime
from collections import deque


class PostureMonitor:

    def __init__(self, alert_limit_seconds=10):

        self.history = deque(maxlen=5)
        self.previous_posture = None
        self.posture_start_time = None
        self.last_posture_change = None
        self.patient_missing_since = None
        self.alert_sent = False

        self.alert_limit_seconds = alert_limit_seconds


    def smooth_posture(self, current_posture):

        if current_posture == "Reposition":

            self.history.clear()

            return "Reposition"

        if current_posture in (
            None, "Unknown", "Unknown position"
        ):

            return self.previous_posture

        self.history.append(current_posture)

        if len(self.history) < 3:
            return self.previous_posture

        most_common = max(
            self.history,
            key=self.history.count
        )

        if self.history.count(most_common) >= 3:
            return most_common

        return self.previous_posture


    def update_posture(self, current_posture):

        if current_posture in (
            None, "Unknown",
            "Unknown position", "Reposition"
        ):

            return False

        if self.previous_posture is None:

            self.previous_posture = current_posture
            self.posture_start_time = time.monotonic()

            return False

        if current_posture != self.previous_posture:

            self.previous_posture = current_posture
            self.posture_start_time = time.monotonic()
            self.alert_sent = False

            self.last_posture_change = (
                datetime.now().astimezone()
                .isoformat(timespec="seconds")
            )

            return True

        return False


    def update_patient_detection(self, patient_detected):

        now = time.monotonic()

        if not patient_detected:

            if self.patient_missing_since is None:
                self.patient_missing_since = now

            return

        if self.patient_missing_since is not None:

            missing_duration = (
                now - self.patient_missing_since
            )

            if self.posture_start_time is not None:

                self.posture_start_time += missing_duration

            self.patient_missing_since = None


    def get_posture_duration(self):

        if self.posture_start_time is None:
            return 0

        if self.patient_missing_since is not None:

            end_time = self.patient_missing_since

        else:

            end_time = time.monotonic()

        duration = end_time - self.posture_start_time

        return max(0, int(duration))


    def check_timer_limit(self):

        if self.posture_start_time is None:
            return False

        return (
            self.get_posture_duration()
            >= self.alert_limit_seconds
        )


    def send_alert(self):

        if self.check_timer_limit():

            self.alert_sent = True

            return "Demo: posture duration threshold reached."

        return None


    def get_last_posture_change(self):

        return self.last_posture_change
