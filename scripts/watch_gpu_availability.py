#!/usr/bin/env python3
"""Send a notification when a monitored NVIDIA GPU has enough free memory."""

import argparse
from datetime import datetime
from email.message import EmailMessage
from functools import partial
from getpass import getpass
import json
import os
from pathlib import Path
import smtplib
import ssl
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen

from gpu_health import query_gpus


NTFY = "https://ntfy.sh"


def publish(topic, title, message, priority=4):
    body = json.dumps({"topic": topic, "title": title, "message": message,
                       "priority": priority}).encode()
    request = Request(NTFY, data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=8) as response:
        return json.load(response)["id"]


def send_qq_mail(address, app_code, title, body):
    message = EmailMessage()
    message["Subject"] = title
    message["From"] = address
    message["To"] = address
    message.set_content(body)
    smtp = smtplib.SMTP_SSL("smtp.qq.com", 465, timeout=8, context=ssl.create_default_context())
    try:
        smtp.login(address, app_code)
        smtp.send_message(message)
    finally:
        smtp.close()
    return "QQ SMTP"


def configure_qq_mail(config_path, address):
    if not sys.stdin.isatty():
        raise SystemExit("Run QQ Mail setup in an interactive server terminal.")
    app_code = "".join(getpass("QQ Mail SMTP authorization code: ").split())
    if not app_code:
        raise SystemExit("No authorization code entered.")
    try:
        send_qq_mail(address, app_code, "GPU 邮件监控测试", "QQ 邮箱的 GPU 提醒通道已连通。")
    except smtplib.SMTPAuthenticationError as error:
        raise SystemExit(f"QQ Mail rejected SMTP login ({error.smtp_code}). Check the authorization code.") from None
    except OSError as error:
        raise SystemExit(f"Test email failed ({type(error).__name__}).") from None

    with tempfile.NamedTemporaryFile(mode="w", dir=config_path.parent, delete=False) as temporary:
        json.dump({"address": address, "app_code": app_code}, temporary)
    try:
        os.replace(temporary.name, config_path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)
    print("Test email accepted by QQ SMTP.")


def publish_qq_mail(config_path, title, message):
    config = json.loads(config_path.read_text())
    try:
        return send_qq_mail(config["address"], config["app_code"], title, message)
    except smtplib.SMTPAuthenticationError as error:
        print(f"QQ Mail rejected SMTP login ({error.smtp_code}). Reconfigure the authorization code.", flush=True)
        raise SystemExit(78) from None


def watch(notify, gpus, threshold, interval, state_path):
    notified = set()
    if state_path.exists():
        notified = set(json.loads(state_path.read_text())) & set(gpus)
    previous = {}
    last_attempt = {}
    last_error = None
    while True:
        try:
            readings = query_gpus(gpus)
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            if str(error) != last_error:
                print(f"GPU query failed: {error}", flush=True)
                last_error = str(error)
            previous.clear()
            time.sleep(interval)
            continue
        last_error = None

        current = {}
        for index, gpu in readings.items():
            index = str(index)
            free, reason = gpu.free_mib, gpu.unavailable_reason
            available = reason is None and free >= threshold
            current[index] = (available, reason)
            if previous.get(index) != current[index]:
                detail = f"unavailable ({reason})" if reason else f"{free} MiB free (threshold {threshold} MiB)"
                print(f"GPU {index}: {detail}", flush=True)
                continue

            if available and index not in notified:
                now = time.monotonic()
                if index in last_attempt and now - last_attempt[index] < 15:
                    continue
                last_attempt[index] = now
                try:
                    message_id = notify(
                        f"LIBERO 训练可用：GPU {index}",
                        f"{datetime.now():%H:%M:%S}，{index} 号卡空闲显存 {free / 1024:.1f} GiB，"
                        f"可以启动 Jev Stage 1（--gpu {index}）。",
                    )
                except (OSError, ValueError, KeyError) as error:
                    print(f"GPU {index} notification failed ({type(error).__name__}); retrying.", flush=True)
                    continue
                print(f"GPU {index} notification accepted ({message_id})", flush=True)
                notified.add(index)
            elif not available and index in notified:
                notified.remove(index)
                last_attempt.pop(index, None)
            else:
                continue

            temporary = state_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(sorted(notified)))
            temporary.replace(state_path)

        previous = current
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    channel = parser.add_mutually_exclusive_group(required=True)
    channel.add_argument("--topic-file", type=Path)
    channel.add_argument("--qq-mail-file", type=Path)
    parser.add_argument("--configure-qq-mail", metavar="ADDRESS")
    parser.add_argument("--gpus", nargs="+", default=["6", "7"])
    parser.add_argument("--free-mib", type=int, default=40960)
    parser.add_argument("--interval", type=float, default=5)
    parser.add_argument("--test-send", action="store_true")
    args = parser.parse_args()
    if args.free_mib <= 0 or args.interval <= 0 or not all(gpu.isdecimal() for gpu in args.gpus):
        parser.error("use nonnegative GPU indices and positive memory/interval values")
    if args.qq_mail_file is not None:
        if args.configure_qq_mail:
            if not args.configure_qq_mail.endswith("@qq.com"):
                parser.error("enter the full QQ Mail address")
            configure_qq_mail(args.qq_mail_file, args.configure_qq_mail)
            return
        if args.test_send:
            publish_qq_mail(args.qq_mail_file, "GPU 邮件监控测试", "QQ 邮箱的 GPU 提醒通道已连通。")
            print("Test email accepted by QQ SMTP.")
            return
        watch(partial(publish_qq_mail, args.qq_mail_file), args.gpus, args.free_mib, args.interval,
              args.qq_mail_file.with_name("qq-mail-state.json"))
        return
    if args.configure_qq_mail:
        parser.error("--configure-qq-mail requires --qq-mail-file")
    topic = args.topic_file.read_text().strip()
    if args.test_send:
        message_id = publish(topic, "GPU 监控测试", "手机推送通道已连通。这是一条测试通知。", priority=3)
        with urlopen(f"{NTFY}/{topic}/json?poll=1&since=all", timeout=8) as response:
            messages = [json.loads(line) for line in response if line.strip()]
        if not any(item.get("id") == message_id for item in messages):
            raise RuntimeError("ntfy did not return the test message from its cache")
        print(f"Test push accepted and read back ({message_id})")
        return
    watch(partial(publish, topic), args.gpus, args.free_mib, args.interval, args.topic_file.with_name("state.json"))


if __name__ == "__main__":
    main()
