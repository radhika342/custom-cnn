import cv2
import time
import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage

os.makedirs("pipeline/alerts", exist_ok=True)

EMAIL_SENDER = "agrawalradhika342@gmail.com"
EMAIL_PASSWORD = "rpsv wuvz hgwj flmy"
EMAIL_RECEIVER = "agrawalradhika342@gmail.com"


class AlertSystem:
    def __init__(self, cooldown=3):
        self.cooldown = cooldown
        self.last_alert_time = 0
        self.alert_count = 0
        self.active = False

    def check(self, intruder_count, frame, timestamp):
        now = time.time()
        if intruder_count > 0:
            self.active = True
            if now - self.last_alert_time >= self.cooldown:
                self.last_alert_time = now
                self.alert_count += 1
                self._fire(intruder_count, frame, timestamp)
        else:
            self.active = False

    def _fire(self, count, frame, timestamp):
        print(f"\n{'='*50}")
        print(f"  INTRUDER ALERT #{self.alert_count}")
        print(f"  Time     : {timestamp}")
        print(f"  Intruders: {count} person(s) in restricted zone")
        print(f"{'='*50}")

        filename = f"pipeline/alerts/alert_{self.alert_count}_{int(time.time())}.jpg"
        cv2.imwrite(filename, frame)
        print(f"  Snapshot : {filename}")

        import threading
        threading.Thread(
            target=self._send_email,
            args=(count, timestamp, filename),
            daemon=True
        ).start()

    def _send_email(self, count, timestamp, snapshot_path):
        try:
            msg = MIMEMultipart()
            msg["From"] = EMAIL_SENDER
            msg["To"] = EMAIL_RECEIVER
            msg["Subject"] = f"[MicroNet] Intruder Alert #{self.alert_count} — {timestamp}"

            body = f"""
INTRUDER DETECTED — Alert #{self.alert_count}

Time     : {timestamp}
Intruders: {count} person(s) detected in restricted zone

Detected by: MicroNet Custom CNN (Phase 3)
Model size : 0.25 MB | Params: 65,043

Snapshot is attached.
            """
            msg.attach(MIMEText(body, "plain"))

            with open(snapshot_path, "rb") as f:
                img = MIMEImage(f.read(), name=os.path.basename(snapshot_path))
                msg.attach(img)

            with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
                server.login(EMAIL_SENDER, EMAIL_PASSWORD)
                server.sendmail(EMAIL_SENDER, EMAIL_RECEIVER, msg.as_string())

            print(f"  Email sent to {EMAIL_RECEIVER}")

        except Exception as e:
            print(f"  Email failed: {e}")
