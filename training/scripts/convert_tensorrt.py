#!/usr/bin/env python3
"""
Convert ONNX Model to TensorRT Engine

Convert ONNX model to TensorRT engine for optimized inference.
This script should be run on the target device (Jetson Nano).

Usage:
    python convert_tensorrt.py --onnx models/yolov8n.onnx --output models/yolov8n.engine
    python convert_tensorrt.py --onnx models/yolov8n.onnx --fp16
"""

import argparse
import logging
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def convert_tensorrt(
    onnx_path: str,
    output_path: str = None,
    fp16: bool = True,
    int8: bool = False,
    workspace: int = 4096,  # MB
    min_batch: int = 1,
    opt_batch: int = 1,
    max_batch: int = 1,
    verbose: bool = False,
):
    """
    Convert ONNX model to TensorRT engine.

    Args:
        onnx_path: Path to ONNX model
        output_path: Output engine path
        fp16: Enable FP16 precision
        int8: Enable INT8 precision (requires calibration)
        workspace: Max workspace size in MB
        min_batch: Minimum batch size
        opt_batch: Optimal batch size
        max_batch: Maximum batch size
        verbose: Enable verbose logging
    """
    try:
        import tensorrt as trt
    except ImportError:
        logger.error("TensorRT not installed. Install with: pip install tensorrt")
        logger.error("On Jetson, TensorRT is pre-installed with JetPack")
        return None

    onnx_path = Path(onnx_path)
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    if output_path is None:
        output_path = onnx_path.with_suffix(".engine")
    else:
        output_path = Path(output_path)

    logger.info("=" * 60)
    logger.info("TensorRT Conversion Configuration")
    logger.info("=" * 60)
    logger.info(f"ONNX model: {onnx_path}")
    logger.info(f"Output engine: {output_path}")
    logger.info(f"FP16: {fp16}")
    logger.info(f"INT8: {int8}")
    logger.info(f"Workspace: {workspace} MB")
    logger.info(f"Batch size: min={min_batch}, opt={opt_batch}, max={max_batch}")
    logger.info(f"TensorRT version: {trt.__version__}")
    logger.info("=" * 60)

    # Create TensorRT logger
    trt_logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.INFO)

    # Create builder
    logger.info("Creating TensorRT builder...")
    builder = trt.Builder(trt_logger)
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, trt_logger)

    # Parse ONNX model
    logger.info("Parsing ONNX model...")
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                logger.error(f"ONNX Parse Error: {parser.get_error(i)}")
            raise RuntimeError("Failed to parse ONNX model")

    logger.info(f"Network inputs: {network.num_inputs}")
    logger.info(f"Network outputs: {network.num_outputs}")

    # Print input/output info
    for i in range(network.num_inputs):
        input_tensor = network.get_input(i)
        logger.info(f"Input {i}: {input_tensor.name}, shape: {input_tensor.shape}")

    for i in range(network.num_outputs):
        output_tensor = network.get_output(i)
        logger.info(f"Output {i}: {output_tensor.name}, shape: {output_tensor.shape}")

    # Create builder config
    logger.info("Configuring builder...")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace * 1024 * 1024)

    # Set precision
    if fp16 and builder.platform_has_fast_fp16:
        logger.info("Enabling FP16 precision")
        config.set_flag(trt.BuilderFlag.FP16)
    elif fp16:
        logger.warning("FP16 not supported on this platform")

    if int8 and builder.platform_has_fast_int8:
        logger.info("Enabling INT8 precision")
        config.set_flag(trt.BuilderFlag.INT8)
        # Note: INT8 requires calibration dataset
        logger.warning("INT8 calibration not implemented - using FP16 fallback")
    elif int8:
        logger.warning("INT8 not supported on this platform")

    # Set optimization profile for dynamic shapes
    profile = builder.create_optimization_profile()
    input_tensor = network.get_input(0)
    input_shape = input_tensor.shape

    # Assuming input shape is [batch, channels, height, width]
    if input_shape[0] == -1:  # Dynamic batch
        min_shape = (min_batch, input_shape[1], input_shape[2], input_shape[3])
        opt_shape = (opt_batch, input_shape[1], input_shape[2], input_shape[3])
        max_shape = (max_batch, input_shape[1], input_shape[2], input_shape[3])
        profile.set_shape(input_tensor.name, min_shape, opt_shape, max_shape)
        config.add_optimization_profile(profile)
        logger.info(f"Set dynamic batch profile: {min_shape} -> {opt_shape} -> {max_shape}")

    # Build engine
    logger.info("Building TensorRT engine (this may take several minutes)...")
    start_time = time.time()

    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError("Failed to build TensorRT engine")

    build_time = time.time() - start_time
    logger.info(f"Engine built in {build_time:.1f} seconds")

    # Save engine
    logger.info(f"Saving engine to {output_path}...")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(serialized_engine)

    # Print file size
    size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info(f"Engine size: {size_mb:.2f} MB")

    logger.info("=" * 60)
    logger.info("Conversion completed successfully!")
    logger.info(f"TensorRT engine saved to: {output_path}")
    logger.info("=" * 60)

    return output_path


def convert_with_trtexec(
    onnx_path: str,
    output_path: str = None,
    fp16: bool = True,
    workspace: int = 2048,
):
    """
    Alternative: Convert using trtexec command-line tool.
    Useful when Python TensorRT binding has issues.
    """
    import subprocess

    onnx_path = Path(onnx_path)
    if output_path is None:
        output_path = onnx_path.with_suffix(".engine")

    cmd = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={output_path}",
        f"--workspace={workspace}",
    ]

    if fp16:
        cmd.append("--fp16")

    logger.info(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        logger.error(f"trtexec failed: {result.stderr}")
        return None

    logger.info(result.stdout)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Convert ONNX to TensorRT")
    parser.add_argument("--onnx", type=str, required=True,
                        help="Path to ONNX model")
    parser.add_argument("--output", type=str, default=None,
                        help="Output engine path")
    parser.add_argument("--fp16", action="store_true", default=True,
                        help="Enable FP16 precision")
    parser.add_argument("--int8", action="store_true",
                        help="Enable INT8 precision")
    parser.add_argument("--workspace", type=int, default=4096,
                        help="Workspace size in MB")
    parser.add_argument("--min-batch", type=int, default=1,
                        help="Minimum batch size")
    parser.add_argument("--opt-batch", type=int, default=1,
                        help="Optimal batch size")
    parser.add_argument("--max-batch", type=int, default=1,
                        help="Maximum batch size")
    parser.add_argument("--verbose", action="store_true",
                        help="Verbose output")
    parser.add_argument("--use-trtexec", action="store_true",
                        help="Use trtexec CLI instead of Python API")

    args = parser.parse_args()

    if args.use_trtexec:
        convert_with_trtexec(
            onnx_path=args.onnx,
            output_path=args.output,
            fp16=args.fp16,
            workspace=args.workspace,
        )
    else:
        convert_tensorrt(
            onnx_path=args.onnx,
            output_path=args.output,
            fp16=args.fp16,
            int8=args.int8,
            workspace=args.workspace,
            min_batch=args.min_batch,
            opt_batch=args.opt_batch,
            max_batch=args.max_batch,
            verbose=args.verbose,
        )


if __name__ == "__main__":
    main()
