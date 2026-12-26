# Veritas Mobile Integration Example

This example demonstrates a clean, credential-free mobile client call (compatible with React Native / Expo `fetch` and Node 22+ `fetch`) against a local Veritas loopback server. Never embed privileged server tokens inside a distributed mobile binary.

## Tested Target
- Runtime check executed via Node.js (`v26.8.1`) against local loopback API (`http://127.0.0.1:<port>`).
- Physical iOS/Android device or simulator was **not** run in this headless CLI session; use `EXPO_PUBLIC_VERITAS_URL=http://<LAN-IP>:8000` only after setting `VERITAS_API_TOKEN` for non-loopback mode.

## Run locally
```sh
node --experimental-strip-types mobile/client-example.ts
```
