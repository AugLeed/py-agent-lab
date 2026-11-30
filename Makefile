.PHONY: init run ask test lint fmt clean

## 初始化：创建虚拟环境并安装依赖（等价于 mvn 首次拉依赖）
init:
	uv sync

## 运行内置演示（Mock 模式，不需要 API Key）
run:
	uv run python -m agentlab

## 单次提问：make ask Q="现在几点？顺便算 365*24"
ask:
	uv run python -m agentlab "$(Q)"

## 运行测试（等价于 mvn test）
test:
	uv run python -m pytest

## 静态检查
lint:
	uv run ruff check src tests

## 格式化
fmt:
	uv run ruff format src tests

## 清理构建产物
clean:
	rm -rf .pytest_cache .ruff_cache dist build
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
