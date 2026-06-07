# OverSpeedX Industry MVP

A local full-stack traffic overspeed detection MVP with:
- A real-website style landing page that splits into **two separate portals**
  (Traffic Authority and Vehicle Owner) with a top navigation bar
- Dark "command center" theme (black + gold) with smooth reveal animations
- Authority sign-up **locked behind an invite code**; open registration for owners
- Manual TOTP 2FA for both authority and owner accounts
- YOLO + ByteTrack / centroid tracking selection
- **Number Plate Recognition via EasyOCR, on by default**, plus a standalone ANPR demo
- Zone-based speed limits and calibration
- **Graduated repeat-offender e-challan escalation** (warning → higher fine → licence suspension)
- Challans + reports for **all** overspeeders (registered and unregistered)
- Vehicle-owner dashboard: challan records, penalties, due dates, licence status,
  and **demo UPI/Paytm/GPay payments** with auto-overdue late fees
- RTSP/IP camera support and local multi-camera worker manager
- FastAPI websocket backend for event streaming
- System health page, event log, and alert outbox (dashboard/email/sms)

## Start quickly
See `RUN_FIRST.md`.
