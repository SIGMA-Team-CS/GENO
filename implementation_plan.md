# GENO — Implementation Plan

## Overview
Geno is a wake-word-activated Linux voice assistant that captures and cleans microphone audio, transcribes speech offline, understands natural-language commands through an LLM agent with offline fallback, confirms destructive operations, executes desktop actions safely on Linux, provides spoken feedback, and offers a desktop graphical interface.

## Teams

### TEAM AI (Mohamed Abutaleb, Mohamed Abdelrazik)
Responsible for the intelligence and language layer of Geno, including speech-to-text recognition and model evaluation, wake-word handling, natural-language intent understanding, LLM agent tool-calling, offline command fallback, and multilingual command support.

### TEAM LINUX (Ahmed Hisham, Abdelrahim)
Responsible for the Linux operating system and hardware layer, including microphone capture and noise reduction, safe system command execution, GNOME and Wayland desktop integration, application control, audio/media/display/system actions, text-to-speech playback, and system package setup.

### TEAM System Design (Adham Fady)
Responsible for the overall system architecture and cross-team integration, including shared component contracts, core agent state management, destructive-action confirmation logic, configuration management, runtime orchestration across voice, text, and GUI modes, and cross-team integration review.

### TEAM GUI (Mohamed Gaber, Mohamed Ayman)
Responsible for the desktop graphical user interface and user experience, including the main voice-control window, visual state indicators, navigation views, quick-command actions, and smooth non-blocking connection between the interface and the core controller.
