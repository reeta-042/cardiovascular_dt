# CardioTwin Mobile (Expo)

React Native / Expo client for CardioTwin. This branch starts with the Expo-first
milestone: full navigation, auth, patient and clinician flows, REST integration,
deep links, charts and the live WebSocket viewer.

Native Bluetooth is deliberately deferred to the prebuild milestone.

## Run

```bash
cd mobile
npm install
cp .env.example .env    # optional; defaults to the deployed API
npm start
```

Then press `a` (Android), `i` (iOS, macOS), or scan the QR with Expo Go.
Expo Go is enough for the JavaScript flows. Native config, a release-like build
and BLE capture need a development or preview build.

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
- Hospital onboarding with `cardiotwin://link?code=...` deep link, QR scanner
  and manual CT-XXXXXX entry
- Consent and raw-retention selection
- Digital twin dashboard: BP/HR hero, ACC/AHA badge, red flags, plain-language
  summary, guideline guidance, prognosis, promoted clinician scenarios
- Trends: 24h / 7d / 30d min-mean-max bands and aortic P(t) waveform
- EHR records list, document upload (PDF/image -> server OCR), manual vitals and
  labs, seed-as-prior + predict
- What-if assistant: chat plus parameter simulation and baseline/scenario chart
- Profile: consent, access grants, sessions, JSON export, sign out

### Clinician
- Triage board with hospital switcher, KPIs, filters, my-patients-only
- Patient detail with Tier 2 hemodynamics, validation badges, prognosis, actions
- Tier 3 cardiologist dossier
- Live WebSocket telemetry viewer (ECG/PPG + vitals)
- What-if simulation with promote-to-patient/cardiologist
- Audit trail
- Patient directory, onboarding and EHR intake
- Link code generation/sharing/revocation
- ESP32 device registration, pairing, credential rotation, revocation
- Hospital settings and member invitations (admin roles)

## Intentional gaps (next milestones)

1. **BLE capture** - `react-native-ble-plx`, CTB1 encoder, CRC-32/SHA-256,
   chunk reassembly, offline `.bin` queue. Requires `expo prebuild` / dev client.
2. **QR rendering for link codes** - codes are generated and shared as text plus
   their `cardiotwin://` payload today; add `react-native-qrcode-svg` with the
   dev client.
3. **Push notifications** - for red-flag alerts and clinician assignments.
4. **Automated tests** - React Query hooks and CTB1 encoder unit tests.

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
  store/        auth session, deep-link code
  navigation/   auth, onboarding, patient tabs, doctor tabs, profile
  screens/      auth, onboarding, patient, doctor, profile
  components/   design system, BP badge, validation badge, red flags, charts
  lib/          formatting and BP helpers
  theme/        colors, spacing, typography
```

## Clinical UI guardrails

- Numbers flagged `validated: false` render the "unvalidated research estimate"
  badge (R, C, SV, eGFR, ASCVD).
- Every what-if surface shows the hypothetical banner.
- Missing twin data shows the server's explicit reason instead of interpolating.
- `/patients/{id}/analysis` returning `report_not_found` renders the onboarding
  checklist instead of an error.
