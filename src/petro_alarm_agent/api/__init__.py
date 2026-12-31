"""API 应用工厂。导入包本身不启动服务。"""

from petro_alarm_agent.api.app import create_app

__all__ = ["create_app"]
