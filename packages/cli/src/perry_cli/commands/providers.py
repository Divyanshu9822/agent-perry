"""`perry providers …` subcommands."""

from typing import Optional

import typer

from perry_core.providers.factory import ProviderFactory

from perry_cli.bootstrap import load_config

providers_app = typer.Typer(help="Inspect provider profiles.")


@providers_app.command("list")
def list_providers(
    config_path: Optional[str] = typer.Option(
        None, "--config", help="Path to config YAML (default: bundled)."
    ),
) -> None:
    """List configured provider profiles and registered provider drivers."""
    config = load_config(config_path)

    typer.echo("\nAvailable Providers:")
    typer.echo("=" * 60)
    for name in config.list_providers():
        marker = " (default)" if name == config.get_default_provider() else ""
        model = config.get_provider_config(name).get("model", "unknown")
        typer.echo(f"  • {name}{marker}")
        typer.echo(f"    Model: {model}")
    typer.echo("=" * 60)

    typer.echo("\nRegistered Provider Drivers:")
    typer.echo("=" * 60)
    for driver in ProviderFactory.list_providers():
        typer.echo(f"  • {driver}")
    typer.echo("=" * 60 + "\n")
