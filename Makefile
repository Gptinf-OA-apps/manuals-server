.PHONY: help build up down restart logs logs-api logs-qdrant health stats clean scrape index chat test backup restore

# Default target
help:
	@echo "🐳 Manuals.Plus Docker Commands"
	@echo ""
	@echo "Setup:"
	@echo "  make setup          - Initial setup (copy .env, build, start)"
	@echo "  make build          - Build Docker images"
	@echo ""
	@echo "Services:"
	@echo "  make up             - Start all services"
	@echo "  make down           - Stop all services"
	@echo "  make restart        - Restart all services"
	@echo "  make restart-api    - Restart API only"
	@echo ""
	@echo "Logs:"
	@echo "  make logs           - View all logs"
	@echo "  make logs-api       - View API logs"
	@echo "  make logs-qdrant    - View Qdrant logs"
	@echo ""
	@echo "Status:"
	@echo "  make health         - Check health"
	@echo "  make stats          - View statistics"
	@echo "  make ps             - List running containers"
	@echo ""
	@echo "Operations:"
	@echo "  make scrape         - Scrape sample data (10 electronics manuals)"
	@echo "  make scrape-all     - Scrape all categories (WARNING: takes hours)"
	@echo "  make index          - Build vector store index"
	@echo "  make chat           - Test chat endpoint"
	@echo ""
	@echo "Maintenance:"
	@echo "  make clean          - Remove containers and volumes"
	@echo "  make backup         - Backup data and storage"
	@echo "  make restore        - Restore from latest backup"
	@echo ""
	@echo "Development:"
	@echo "  make shell          - Open shell in API container"
	@echo "  make test           - Run tests"
	@echo "  make rebuild        - Rebuild and restart"

# Setup
setup:
	@echo "🚀 Setting up Manuals.Plus..."
	@if [ ! -f .env ]; then \
		cp env.example .env; \
		echo "✓ Created .env file"; \
		echo "⚠️  Please edit .env and add your OPENAI_API_KEY"; \
		exit 1; \
	fi
	@echo "✓ Building images..."
	@docker-compose build
	@echo "✓ Starting services..."
	@docker-compose up -d
	@echo "✓ Waiting for services to be ready..."
	@sleep 10
	@make health
	@echo ""
	@echo "✅ Setup complete!"
	@echo "📚 Swagger UI: http://localhost:8000/docs"
	@echo "🔍 Qdrant Dashboard: http://localhost:6333/dashboard"

build:
	@echo "🔨 Building Docker images..."
	@docker-compose build

# Service management
up:
	@echo "🚀 Starting services..."
	@docker-compose up -d
	@echo "✓ Services started"
	@make ps

down:
	@echo "🛑 Stopping services..."
	@docker-compose down
	@echo "✓ Services stopped"

restart:
	@echo "🔄 Restarting all services..."
	@docker-compose restart
	@echo "✓ Services restarted"

restart-api:
	@echo "🔄 Restarting API..."
	@docker-compose restart api
	@echo "✓ API restarted"

# Logs
logs:
	@docker-compose logs -f

logs-api:
	@docker-compose logs -f api

logs-qdrant:
	@docker-compose logs -f qdrant

# Status
health:
	@echo "🏥 Checking health..."
	@curl -s http://localhost:8000/health | jq || echo "❌ API not responding"

stats:
	@echo "📊 System statistics..."
	@curl -s http://localhost:8000/stats | jq || echo "❌ API not responding"

ps:
	@docker-compose ps

# Operations
scrape:
	@echo "🔍 Scraping 10 electronics manuals (sample)..."
	@curl -X POST http://localhost:8000/scrape \
		-H "Content-Type: application/json" \
		-d '{"category": "electronics", "max_manuals": 10}' | jq
	@echo "✓ Scraping complete"

scrape-all:
	@echo "⚠️  WARNING: This will scrape ALL categories and may take hours!"
	@read -p "Are you sure? (yes/no): " confirm; \
	if [ "$$confirm" = "yes" ]; then \
		curl -X POST http://localhost:8000/scrape-all \
			-H "Content-Type: application/json" \
			-d '{"delay_between_categories": 10}' | jq; \
	else \
		echo "Cancelled"; \
	fi

index:
	@echo "📚 Building vector store index..."
	@curl -X POST http://localhost:8000/build-index | jq
	@echo "✓ Index built"

chat:
	@echo "💬 Testing chat endpoint..."
	@curl -X POST http://localhost:8000/chat \
		-H "Content-Type: application/json" \
		-d '{"question": "How do I set up a Bluetooth speaker?"}' | jq
	@echo ""

# Maintenance
clean:
	@echo "🧹 Cleaning up..."
	@read -p "This will remove all containers and volumes. Continue? (yes/no): " confirm; \
	if [ "$$confirm" = "yes" ]; then \
		docker-compose down -v; \
		echo "✓ Cleaned up"; \
	else \
		echo "Cancelled"; \
	fi

backup:
	@echo "💾 Creating backup..."
	@mkdir -p backups
	@tar -czf backups/backup_$$(date +%Y%m%d_%H%M%S).tar.gz data/ storage/
	@echo "✓ Backup created in backups/"
	@ls -lh backups/ | tail -1

restore:
	@echo "📦 Available backups:"
	@ls -1 backups/backup_*.tar.gz 2>/dev/null || echo "No backups found"
	@read -p "Enter backup filename to restore: " backup; \
	if [ -f "backups/$$backup" ]; then \
		echo "Stopping services..."; \
		docker-compose down; \
		echo "Restoring backup..."; \
		tar -xzf "backups/$$backup"; \
		echo "Starting services..."; \
		docker-compose up -d; \
		echo "✓ Restore complete"; \
	else \
		echo "❌ Backup not found"; \
	fi

# Development
shell:
	@docker-compose exec api /bin/bash

test:
	@echo "🧪 Running tests..."
	@docker-compose exec api python -m pytest tests/ || echo "No tests found"

rebuild:
	@echo "🔨 Rebuilding and restarting..."
	@docker-compose up -d --build
	@echo "✓ Rebuild complete"

# Production
prod-up:
	@echo "🚀 Starting production services..."
	@docker-compose --profile production up -d
	@echo "✓ Production services started"

prod-down:
	@echo "🛑 Stopping production services..."
	@docker-compose --profile production down
	@echo "✓ Production services stopped"

