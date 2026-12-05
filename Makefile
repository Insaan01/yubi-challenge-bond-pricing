IMAGE_NAME := yubi-bond-engine:latest

.PHONY: build run test bench all clean

build:
	docker build -t $(IMAGE_NAME) .

run: build
	docker run --rm $(IMAGE_NAME)

test: build
	docker run --rm $(IMAGE_NAME) pytest -v

bench: build
	docker run --rm $(IMAGE_NAME) python -m src.benchmark

clean:
	docker rmi -f $(IMAGE_NAME) 2>/dev/null || true