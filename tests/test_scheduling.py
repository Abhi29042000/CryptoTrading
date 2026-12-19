import xml.etree.ElementTree as ET
from pathlib import Path

SCHED = Path(__file__).resolve().parents[1] / "scheduling"


def test_task_scheduler_xml_is_valid_weekday_0845():
    root = ET.parse(SCHED / "tradedesk-morning.xml").getroot()
    ns = {"t": "http://schemas.microsoft.com/windows/2004/02/mit/task"}
    assert root.find(".//t:StartBoundary", ns).text.endswith("T08:45:00")
    days = {el.tag.split("}")[1] for el in root.find(".//t:DaysOfWeek", ns)}
    assert days == {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday"}
    assert root.find(".//t:Arguments", ns).text == "-m jobs.morning"


def test_cron_and_systemd_use_ist_0845_weekdays():
    cron = (SCHED / "crontab.txt").read_text()
    assert "CRON_TZ=Asia/Kolkata" in cron and "45 8 * * 1-5" in cron
    timer = (SCHED / "tradedesk-morning.timer").read_text()
    assert "OnCalendar=Mon..Fri 08:45:00 Asia/Kolkata" in timer
    assert "jobs.morning" in (SCHED / "tradedesk-morning.service").read_text()
