# GENO - Modular CustomTkinter Structure

## Folder structure
- `main.py`: main window, persistent sidebar/header/footer, navigation and shared app services.
- `pages/home_page.py`: Home page class and Home UI.
- `pages/history_page.py`: History page class.
- `pages/terminal_page.py`: Terminal page class.
- `pages/settings_page.py`: complete Settings page class and UI.
- `pages/help_page.py`: Help page class.
- `pages/styles.py`: shared colors.

## Run
1. Keep your existing `icons` folder beside `main.py` if you use the PNG icons. Legacy JPEG icons are also supported.
2. Install dependencies:
   `pip install customtkinter pillow`
3. From this folder run:
   `python main.py`

## Architecture
Every page inherits from `ctk.CTkFrame` and is created inside the persistent `content_frame`.
The main window is the only `ctk.CTk` instance and the only place that calls `mainloop()`.

## Notes
- The Settings page UI is implemented directly in `pages/settings_page.py`; no separate Settings module is required.
- The Home orb animation and listening state are managed by `GenoApp`, while the Home UI is built by `HomePage`.
- This is a structural refactor; it does not add actual speech recognition functionality.
