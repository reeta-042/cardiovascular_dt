# CardioSynX Mobile (Expo)

React Native / Expo client for CardioSynX: navigation, auth, patient and
clinician flows, REST integration, deep links, charts, the live waveform viewer
and direct recording from the CardioSynX wearable over Bluetooth.

## Run

```bash
cd mobile
npm install
cp .env.example .env    # optional; defaults to the deployed API
npm start
```

Then press `a` (Android), `i` (iOS, macOS), or scan the QR with Expo Go.
Expo Go is enough for the JavaScript flows. Wearable recording uses native
Bluetooth, so it needs a development or preview build.

The app now ships with `expo-dev-client`. To force Expo Go for JS-only work:

```bash
npx expo start --go
```

## Environment

| Variable | Purpose |
| --- | --- |
| `EXPO_PUBLIC_API_BASE_URL` | FastAPI base URL, e.g. `https://cardiovascular-dt.onrender.com` |
| `EXPO_PUBLIC_WS_BASE_URL` | Optional WebSocket base; defaults to the API URL with ws/wss |

Use `10.0.2.2` instead of `127.0.0.1` on the Android emulator. A physical device
needs your machine's LAN IP or the deployed backend. `EXPO_PUBLIC_*` values are
embedded in the bundle at build time and are not secret.

## Build

The app is configured for EAS Build. `ios/` and `android/` are generated and
git-ignored; never edit them by hand. `eas.json` defines `development`,
`preview` and `production` profiles, with the preview/production API URL baked
in.

The first build has not been run. Follow **[BUILD.md](./BUILD.md)** for the
checklist, project linking, credentials and the exact commands.

Quick reference once the project is linked:

```bash
npx eas-cli@latest build --platform android --profile preview
```

## What is implemented

### Patient
- Login, register (patient/staff), password reset request + confirm
- Hospital onboarding with `cardiosynx://link?code=...` deep link, QR scanner
  and manual CT-XXXXXX entry
- Consent and recording-retention selection
- Digital twin dashboard: BP/HR hero, ACC/AHA badge, red flags, plain-language
  summary, guideline guidance and prognosis
- Trends: 24h / 7d / 30d min-mean-max bands and aortic pressure waveform
- EHR records list, document upload (PDF/image -> server OCR), manual vitals and
  labs, seed-as-prior + predict
- Wearable: scan, connect, live heart signal and pulse view, 30-second
  recording, offline storage, upload and batch sync
- Profile: consent, access grants, sessions, data export, sign out

### Clinician
- Triage board with hospital switcher, KPIs, filters, my-patients-only
- Patient detail with Tier 2 hemodynamics, validation badges, prognosis, actions
- Tier 3 cardiologist dossier
- Live monitor for shared patient waveforms and vitals
- What-if simulation with cardiologist-dossier promotion (clinician-only)
- Audit trail
- Patient directory, onboarding and EHR intake
- Link code generation/sharing/revocation
- Wearable registration, pairing, credential rotation, revocation
- Hospital settings and member invitations (admin roles)

## Wearable protocol

The Bluetooth contract lives in **[BLE_PROTOCOL.md](./BLE_PROTOCOL.md)**: GATT
UUIDs, notification framing, control commands, sample format and the CTB1
recording layout. The phone never simulates samples: a recording is built only
from data the wearable sends, verified against its checksums, saved as a
`.bin` file and uploaded to the backend.

## Remaining gaps

1. **Push notifications** - for red-flag alerts and clinician assignments.
2. **Automated tests** - React Query hooks and encoder unit tests.

## Brand assets

Icons and the splash mark are generated from one geometry:

```bash
python scripts/generate-brand-assets.py
```

Requires Pillow. `assets/icon.png` is RGB with no alpha; the splash and adaptive
foreground are transparent.

## Structure

```text
src/
  api/          client (JWT refresh, StageError), auth, patients, hospitals, devices, assistant
  ble/          Bluetooth controller, frames, CTB1 encoder, offline queue, store
  store/        auth session, deep-link code
  navigation/   auth, onboarding, patient tabs, doctor tabs, profile
  screens/      auth, onboarding, patient, doctor, profile
  components/   design system, BP badge, validation badge, red flags, charts, live waveform
  lib/          formatting and BP helpers
  theme/        colors, spacing, typography
```

## Clinical UI guardrails

- Simulations are clinician-only. The patient app has no what-if or scenario feed.
- Numbers flagged `validated: false` render the "unvalidated research estimate"
  badge (R, C, SV, eGFR, ASCVD).
- Every clinician simulation surface shows the hypothetical banner.
- Missing twin data shows the server's explicit reason instead of interpolating.
- `/patients/{id}/analysis` returning `report_not_found` renders the onboarding
  checklist instead of an error.
