# Send Shoot to Mac Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Let the lead send all recordings of the active session directly from participating phones to one Mac.

**Architecture:** Keep commands and progress on the existing encrypted rig link. Discover an opt-in Mac with Bonjour and stream originals directly over authenticated Network.framework connections. Use the existing session UUID as the shoot identity.

**Tech Stack:** Swift, SwiftUI, Network, Security, CryptoKit, Swift Testing.

- [ ] Test a partial retry, duplicate, damaged payload and independent take paths in ShootTransferTests. Implement ShootStore with bounded chunks, SHA-256 and atomic publication. Never remove phone originals.
- [ ] Test loopback transfer and wrong-code rejection. Implement ShootTransfer with TLS pairing, a bounded manifest, timeouts, cancellation and per-phone progress.
- [ ] Route a session-scoped command through RigMessage and Rig. Require explicit follower permission. Test leader-only delivery with the in-memory rig.
- [ ] Add File > Receive Shoot on the Mac and Send Shoot to Mac in Capture Session. Declare Bonjour access, build both apps without signing and run focused tests.
- [ ] Device acceptance: four phones, five takes, disconnect one mid-file, retry and compare all 20 MOVs. Reject a wrong code, check original files remain and confirm an unrelated session is never sent.
