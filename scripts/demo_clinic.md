# Film a CardioSynX demo

## Replay on a computer

Open **CardioSynX-demo.html** in a browser. The replay includes its own data and PDF. Choose **Play recording**, open the two visit summaries, toggle the curves and choose **Save doctor PDF**. This is a standalone replay of the local test, separate from the Expo app. The sample is synthetic and the wording comes from built-in rules.

The latest simulated cuff value is 120/80. The wearable estimate uses the clinic record and the current 30-second capture. The comparison uses a different baseline, the longitudinal filter across visits. The scenario adds five beats per minute while holding the other model inputs fixed. It is hypothetical and leaves the saved chart unchanged.

## Run a private clinic for the Expo app

Run from the backend repository root with the project model files and runtime and development dependencies installed. For a checkout at d7e8a84, copy both demo_clinic.py and demo_clinic.html from this package into scripts first.

1. Run `python scripts/demo_clinic.py` and leave it running. The server binds to 127.0.0.1 on port 8765, uses a temporary database, requires login, and prints the two local logins. Keep the console out of the video. These credentials work only for this run. Ctrl+C closes the clinic. The synthetic HTML and PDF remain under artifacts/demo-clinic.
2. For an Android development client with USB debugging and local HTTP enabled, map the port and start Expo from the patched mobile directory in another PowerShell terminal. A production build pointing to Render will keep using Render.

```powershell
adb reverse tcp:8765 tcp:8765
$env:EXPO_PUBLIC_API_BASE_URL = 'http://127.0.0.1:8765'
$env:EXPO_PUBLIC_WS_BASE_URL = 'ws://127.0.0.1:8765'
npx expo start --dev-client --clear
```

3. Use a separate development app session. Sign out of the hosted account before switching servers. Sign in with the local doctor credentials and select **Synthetic Demo Patient** in **Synthetic Demo Clinic**. Open the live monitor to see a repeating 30-second synthetic ECG and PPG stream. The preview repeats without creating new patient records. The patient login shows saved readings. The simulator sends data straight to the backend and does not emulate a Bluetooth device on the phone.
4. Open the patient details, then What-if. Increase the displayed heart rate by five, leave the pressures unchanged and run. A pressure target instead triggers a different calculation that fits the supplied target. Promote only if another scenario should be added. One is already in the dossier. Open the cardiologist dossier, preview, then save a copy. Acknowledge only after opening the correct PDF. Promotion records the scenario for review and sends no message.
5. Sign out and stop the demo. Close this development terminal and restart Expo in a clean shell with the normal URLs. Remove the mapping with `adb reverse --remove tcp:8765`. Keep real accounts, real wearables and real records separate from this clinic.

## Reproduce the test

`python scripts/demo_clinic.py --check` runs once on a free loopback port and exits. It creates the hospital and both accounts, assigns the patient to the doctor, records consent, registers a synthetic device and pairs it. At each of three visits it submits clinic data to POST /ehr/records and POST /ehr/priors before uploading a CTB1 recording to POST /sensor/uploads. The normal records endpoint already handles eligible priors. The demo calls the prior endpoint explicitly to test it. The run verifies the prior-aware fusion mode and saved packet, the WebSocket relay, both summaries, separate chart curves, clinician-only promotion, unchanged patient state, PDF digest and patient access denial.

The default demo does not call a hosted model. To test only synthetic data with configured providers, use `python scripts/demo_clinic.py --ai --check`. This allows external requests and may use provider quota. Check the source and reason printed for each view. A passing workflow with rule-based wording is possible. Production keys belong on the server only.

## Check a hosted release

- Verify that Render deployed the intended master commit. The health endpoint reports configured providers only. For an actual provider test run `python -m deployment.check_narratives` in the backend environment with hosted narratives enabled. It probes configured models with synthetic facts. Exit code 2 means the check was skipped. Inspect the API switches, keys, model access and provider errors there.
- For a signed-in doctor, refresh analysis and dossier, then run a **new** scenario. Read validation_status.explanation_source, explanation_model and explanation_skip_reason. The deterministic field refers to the numerical calculation. AI wording can be present when that field is true. Urgent cases use local safety instructions. Past saved scenario text is retained.
- Deploying the API does not install client changes. The mobile patch requires integration into feature/mobile-app and delivery to the phone. A binary with the native BLE and sharing modules is needed. Test the Android PDF viewer and folder picker on the presentation phone.
