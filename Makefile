.PHONY: setup check-data intermediates panels tables exhibits test lint format paper clean-paper

# Download and unpack the data release (36 GB) into data/.
setup:
	bash scripts/install-tools.sh
	bash scripts/download.sh

# Compare the download with the release that the paper uses.
check-data:
	uv run python scripts/check_data.py

# Shared tables built from the release (several hours, resumes where it stopped).
intermediates:
	uv run python scripts/build_intermediates.py

# Ends of markets, record of every investor, sample and panel for Politics, Sports and Crypto.
panels:
	uv run python -m src.letter.build_market_ends
	uv run python -m src.letter.build_wallet_record all
	uv run python -m src.letter.build_panel all politics sports crypto

# Estimates and intervals (output/letter/), then tables and figures (research/letter/).
tables:
	uv run python -m src.letter.tables politics sports crypto
	uv run python -m src.letter.exhibits

# Tables and figures from the result files in output/letter/. Needs no data.
exhibits:
	uv run python -m src.letter.exhibits

test:
	uv run pytest tests/ -q

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

# Manuscript and online appendix as PDF (needs LaTeX with latexmk).
paper:
	cd research/letter && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
	cd research/letter && latexmk -pdf -interaction=nonstopmode -halt-on-error supplement.tex

clean-paper:
	cd research/letter && latexmk -c main.tex && latexmk -c supplement.tex
