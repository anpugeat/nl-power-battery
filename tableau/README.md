# tableau/

This folder holds the project's Tableau dashboard. It has six tabs: an overview, the forecast, the market, the weather, the battery and the live record.

- `nl-power-battery.twbx` is the workbook, with a copy of its data inside. It opens in Tableau Desktop Public Edition, which is free.
- `tableau/data/` holds the CSV files the workbook reads. Code writes them from the project's saved results, so they are not kept in git.
- The Live tab reads a Google Sheet instead. The morning job on GitHub writes it after each forecast, and Tableau Public reads it again about once a day.

## Bringing it up to date

1. Run `python -m src.pipeline`. Its last two stages write the files in `tableau/data/` and the check sheet, `reports/dashboard_checks.md`.
2. Open the workbook. Choose Data, then each data source's name, then Refresh.
3. Set Period to All and hold the seven lines of the check sheet beside the tabs.
4. Save the workbook, then choose File and Save to Tableau Public.