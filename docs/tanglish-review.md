# Tanglish commands: review list

**Needs native-speaker review.** A developer wrote these examples. Nobody who speaks Tamil natively has checked them.

For each line: would someone really say this, and does it mean what JARVIS understands? Write `yes`, or the natural wording. Other spellings and missing phrases are welcome below the table.

When done, put your name and the date into `REVIEWED` in `planning/tanglish.py`. New wording goes into `PATTERNS` and `EXAMPLES` there; `tests/test_intent_names.py` checks every example.

## Requests

| Said | JARVIS understands | Correct? |
|---|---|---|
| app-a run pannu | start the project app-a | |
| app-a va start pannunga | start the project app-a | |
| timetable scheduler ottu | start the project timetable-scheduler | |
| app-a start panni vidu | start the project app-a | |
| firefox open pannu | open the application firefox | |
| laptop la firefox open pannunga | open the application firefox | |
| firefox thora | open the application firefox | |
| laptop check pannu | say how the device laptop is doing | |
| laptop battery evlo iruku | say how the device laptop is doing | |
| laptop epdi iruku | say how the device laptop is doing | |
| app-a oduthaa | say whether app-a is running | |
| timetable scheduler running ah | say whether timetable-scheduler is running | |
| laptop la app-a run aagutha | say whether app-a is running, on the laptop | |
| ai club website odikittu iruka | say whether AI_CLUB_WEBSITE is running | |
| app-a check pannu | run the tests of app-a | |
| app-a la error iruka paaru | run the tests of app-a | |
| ai club la errors check pannunga | run the tests of AI_CLUB_WEBSITE | |
| app-a test pannu | run the tests of app-a | |
| app-a oda tests run pannu | run the tests of app-a | |
| timetable tests ottu | run the tests of timetable-scheduler | |
| app-a fix pannu | fix the errors in app-a (on a separate branch) | |
| app-a la irukura errors fix pannunga | fix the errors in app-a (on a separate branch) | |
| ai club error sari pannu | fix the errors in AI_CLUB_WEBSITE (on a separate branch) | |
| app-a va seri pannidu | fix the errors in app-a (on a separate branch) | |

## Earlier work (wording in `planning/history.py`)

| Said | JARVIS understands | Correct? |
|---|---|---|
| nethu project continue pannu | go on with the project worked on yesterday | |
| netru project continue pannu | the same | |
| munthanethu project continue pannunga | go on with the project worked on the day before yesterday | |
| நேற்று project continue pannu | go on with the project worked on yesterday | |

## Must not start anything

| Said | Because it is | Correct? |
|---|---|---|
| app-a run panna vendam | a refusal | |
| tests run pannadha | a refusal | |
| epdi tests run pannanum | a question | |

## Missing phrases

| Phrase | Meaning |
|---|---|
| | |
