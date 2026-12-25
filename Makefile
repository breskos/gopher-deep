.PHONY: all test race vet lint bench cover gpu

all: vet test

test:
	go test ./...

# The module for graphics cards. Tests are skipped without a card.
gpu:
	cd gpu && go vet ./... && go test ./...

race:
	go test -race -short ./...

vet:
	go vet ./...

lint:
	golangci-lint run

bench:
	go test -run=^$$ -bench=. -benchmem ./...

cover:
	go test -coverpkg=./... -coverprofile=coverage.out ./...
	go run ./internal/cmd/covercheck -min 99 coverage.out
