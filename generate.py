import argparse
import json
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

WORDS = [
    "the",
    "be",
    "to",
    "of",
    "and",
    "a",
    "in",
    "that",
    "have",
    "I",
    "it",
    "for",
    "not",
    "on",
    "with",
    "he",
    "as",
    "you",
    "do",
    "at",
    "this",
    "but",
    "his",
    "by",
    "from",
    "they",
    "we",
    "say",
    "her",
    "she",
    "or",
    "an",
    "will",
    "my",
    "one",
    "all",
    "would",
    "there",
    "their",
    "what",
    "so",
    "up",
    "out",
    "if",
    "about",
    "who",
    "get",
    "which",
    "go",
    "me",
    "when",
    "make",
    "can",
    "like",
    "time",
    "no",
    "just",
    "him",
    "know",
    "take",
    "people",
    "into",
    "year",
    "your",
    "good",
    "some",
    "could",
    "them",
    "see",
    "other",
    "than",
    "then",
    "now",
    "look",
    "only",
    "come",
    "its",
    "over",
    "think",
    "also",
    "back",
    "after",
    "use",
    "two",
    "how",
    "our",
    "work",
    "first",
    "well",
    "way",
    "even",
    "new",
    "want",
    "because",
    "any",
    "these",
    "give",
    "day",
    "most",
    "us",
    "document",
    "paper",
    "text",
    "page",
    "form",
    "letter",
    "note",
    "record",
    "file",
    "data",
    "information",
    "content",
    "message",
    "report",
    "statement",
    "article",
    "paragraph",
    "sentence",
    "invoice",
    "receipt",
    "contract",
    "agreement",
    "certificate",
    "license",
    "permit",
    "warranty",
]


def get_font_paths():
    return [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Times.ttc",
        "/System/Library/Fonts/Courier.dfont",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Georgia.ttf",
        "/System/Library/Fonts/Supplemental/Verdana.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ]


def get_random_font(min_size=16, max_size=32):
    size = random.randint(min_size, max_size)
    font_paths = get_font_paths()
    available_fonts = [p for p in font_paths if Path(p).exists()]
    font_path = random.choice(available_fonts)
    return ImageFont.truetype(font_path, size)


def generate_random_line():
    word_count = random.randint(3, 12)
    return " ".join(random.choice(WORDS) for _ in range(word_count))


def generate_image(index, output_dir):
    degrees = random.randint(0, 359)

    img = Image.new("L", (480, 480), color=255)
    draw = ImageDraw.Draw(img)

    line_count = random.randint(2, 8)
    margin_top = random.randint(20, 60)
    margin_left = random.randint(20, 60)
    line_spacing = random.randint(5, 20)

    y_position = margin_top

    for _ in range(line_count):
        line_text = generate_random_line()
        font = get_random_font()

        x_position = margin_left + random.randint(-10, 30)

        draw.text((x_position, y_position), line_text, fill=0, font=font)

        bbox = draw.textbbox((x_position, y_position), line_text, font=font)
        text_height = bbox[3] - bbox[1]
        y_position += text_height + line_spacing + random.randint(-5, 10)

        if y_position > 420:
            break

    if degrees != 0:
        img = img.rotate(-degrees, expand=False, fillcolor=255)

    img = img.point(lambda x: 0 if x < 128 else 255, "1")

    filename = f"sample-{index:04d}.png"
    filepath = output_dir / filename
    img.save(filepath)

    return filename, degrees


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic training data for text orientation detection")
    parser.add_argument("-o", "--output", required=True, type=Path, help="output path for images and answersheet.json")
    parser.add_argument("-c", "--count", type=int, required=True, help="number of samples to generate")

    args = parser.parse_args()

    output_path = args.output
    output_path.mkdir(parents=True, exist_ok=True)

    answersheet = []
    for i in range(args.count):
        filename, degrees = generate_image(i, output_path)
        answersheet.append({"filename": filename, "degrees": degrees})

    answersheet_path = output_path / "answersheet.json"
    with open(answersheet_path, "w") as f:
        json.dump(answersheet, f, indent=2)

    print(f"Answersheet saved to {answersheet_path} with {args.count} samples")


if __name__ == "__main__":
    main()
