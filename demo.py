"""Command-line demo for the fine-tuned resume parser."""
import json

from resume_parser.config import SAMPLE_RESUME
from resume_parser.model import ResumeModel
from resume_parser.parser import parse_resume

def main():
    parser_model = ResumeModel()
    parser_model.load()

    # Run sample resume first
    print("=" * 60)
    print("SAMPLE RESUME DEMO")
    print("=" * 60)
    print("Parsing sample resume...")
    sample_result = parse_resume(parser_model, SAMPLE_RESUME)
    print(json.dumps(sample_result["normalized"], indent=2))

    # Interactive mode
    print("\n" + "=" * 60)
    print("INTERACTIVE MODE")
    print("=" * 60)
    print("Paste a resume, then press Enter twice to submit.")
    print("Type 'quit' to exit.\n")

    while True:
        lines = []
        try:
            while True:
                line = input()
                if line.strip().lower() == 'quit':
                    print("Bye!")
                    return
                lines.append(line)
                if len(lines) >= 2 and lines[-1] == '' and lines[-2] == '':
                    break
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return

        resume_text = '\n'.join(lines).strip()
        if not resume_text:
            continue

        print("\nParsing...\n")
        result = parse_resume(parser_model, resume_text)
        print(json.dumps(result["normalized"], indent=2))
        if not result["is_valid"]:
            print("\nValidation errors:")
            for error in result["validation_errors"]:
                print(f"- {error}")
        print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    main()
