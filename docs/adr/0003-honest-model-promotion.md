# ADR 0003: Report failed gates instead of forcing a champion

Status: accepted

A model is promoted only when all configured gates pass. A SAKT model that does
not beat BKT by the required margin remains unpromoted and BKT stays in service.
Reports preserve the individual gate verdicts and calibration metrics so a failed
experiment remains auditable.
