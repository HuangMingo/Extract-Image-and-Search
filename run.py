from app.config import Settings
from app.ui import launch

APP_SETTINGS = Settings()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    launch(settings=APP_SETTINGS, inbrowser=not args.no_browser)
