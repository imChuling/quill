import argparse

from ui.app_web import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Open MIDI or recorded audio in Quill.")
    parser.add_argument("files", nargs="*")
    raise SystemExit(main(parser.parse_args().files))
