/**
 * The morning timer of nl-power-battery.
 *
 * GitHub starts its own schedules hours late, so this script starts the daily forecast on time.
 * It runs in Google Apps Script, in the project's Google account. This file is a copy for the record:
 * changing it here changes nothing until it is pasted into Apps Script again.
 *
 * The GitHub token is NOT in this file. It is kept in the script's properties, under the name GITHUB_TOKEN.
 */

const REPOSITORY = 'anpugeat/nl-power-battery';   // owner and name of the repository on GitHub
const WORKFLOW = 'daily-forecast.yml';            // the file in .github/workflows that holds the morning job
const BRANCH = 'main';                            // the branch the job runs on
const CLOCK = 'Europe/Amsterdam';                 // the auction's clock, summer and winter
const TIMES = [[10, 0], [10, 30], [11, 0]];       // hour and minute of each start. Google keeps to a time within 15 minutes

/** Ask GitHub to start the morning job now. The three timers call this, and so can you, with the Run button. */
function startMorningJob() {
  const token = PropertiesService.getScriptProperties().getProperty('GITHUB_TOKEN');
  if (!token) {
    throw new Error('The script property GITHUB_TOKEN is not set, so GitHub cannot be asked.');
  }
  const response = UrlFetchApp.fetch(
    'https://api.github.com/repos/' + REPOSITORY + '/actions/workflows/' + WORKFLOW + '/dispatches',
    {
      method: 'post',
      contentType: 'application/json',
      headers: { Authorization: 'Bearer ' + token, Accept: 'application/vnd.github+json' },
      payload: JSON.stringify({ ref: BRANCH }),
      muteHttpExceptions: true,                   // so that a refusal comes back as an answer to read, not as a crash
    });
  const code = response.getResponseCode();
  if (code < 200 || code >= 300) {
    throw new Error('GitHub answered ' + code + ' and did not start the job: ' + response.getContentText().slice(0, 300));
  }
  console.log('GitHub answered ' + code + '. The morning job is starting.');
}

/** Run once by hand: remove this script's old timers, and set the three daily ones. */
function setTimers() {
  ScriptApp.getProjectTriggers()
    .filter(function (trigger) { return trigger.getHandlerFunction() === 'startMorningJob'; })
    .forEach(function (trigger) { ScriptApp.deleteTrigger(trigger); });
  TIMES.forEach(function (time) {
    ScriptApp.newTrigger('startMorningJob').timeBased()
      .atHour(time[0]).nearMinute(time[1]).everyDays(1).inTimezone(CLOCK).create();
  });
  console.log('Set ' + TIMES.length + ' daily timers on the ' + CLOCK + ' clock.');
}