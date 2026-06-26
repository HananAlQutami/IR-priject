#!/usr/bin/env python3
"""
Information Retrieval System
Main entry point for the application
"""
import sys
import os

# Add services directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'services'))

from services.api_gateway import create_app


def main():
    """Main function to start the IR system"""
    
    # Get configuration from environment or use defaults
    data_dir = os.environ.get('DATA_DIR', './data')
    models_dir = os.environ.get('MODELS_DIR', './models')
    host = os.environ.get('HOST', '0.0.0.0')
    port = int(os.environ.get('PORT', 5000))
    
    print("=" * 60)
    print("  Information Retrieval System")
    print("  SOA Architecture with Multiple Representation Methods")
    print("=" * 60)
    print()
    print(f"Data directory: {data_dir}")
    print(f"Models directory: {models_dir}")
    print(f"Server: http://{host}:{port}")
    print()
    
    # Create Flask app
    app = create_app(data_dir=data_dir, models_dir=models_dir)
    
    print("Starting server...")
    print(f"Open http://{host}:{port} in your browser")
    print()
    
    app.run(host=host, port=port, debug=True)


if __name__ == '__main__':
    main()
