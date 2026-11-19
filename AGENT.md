# AGENT Guide

Follow the project implementation plan and keep work aligned with each team's scope.

## Teams

- **TEAM AI (Mohamed Abutaleb, Mohamed Abdelrazik)**: Speech recognition, wake-word handling, natural-language intent understanding, LLM agent behavior, and offline language fallbacks.
- **TEAM LINUX (Ahmed Hisham, Abdelrahim)**: Microphone capture, noise reduction, Linux/GNOME/Wayland desktop integration, safe OS action execution, text-to-speech output, and system dependencies.
- **TEAM System Design (Adham Fady)**: Overall system architecture, shared component contracts, controller state management, confirmation safety flow, configuration, and cross-team integration.
- **TEAM GUI (Mohamed Gaber, Mohamed Ayman)**: Desktop graphical interface, visual states, navigation views, user interactions, and non-blocking UI integration with the controller.

## Guidelines
- Stay within the assigned team's scope and coordinate shared contract changes with **System Design**.
- Keep OS execution safe by validating intents, confirming destructive actions, and avoiding raw shell strings.
- Keep components decoupled and testable offline.
