import { NextRequest, NextResponse } from "next/server";
import { readFile, stat } from "fs/promises";
import path from "path";

/**
 * API route to serve local LeRobot dataset files.
 *
 * When LOCAL_DATASET_ROOT is set, this route serves files from that directory.
 * URL pattern: /api/local/{org}/{dataset}/resolve/main/{...filepath}
 * Maps to:     {LOCAL_DATASET_ROOT}/{org}/{dataset}/{...filepath}
 *
 * The "/resolve/main/" segment is stripped to match the HuggingFace URL convention
 * used by the rest of the app.
 */

const LOCAL_DATASET_ROOT = process.env.LOCAL_DATASET_ROOT || "";

// MIME types for common dataset file types
const MIME_TYPES: Record<string, string> = {
  ".json": "application/json",
  ".jsonl": "application/jsonl",
  ".parquet": "application/octet-stream",
  ".mp4": "video/mp4",
  ".avi": "video/x-msvideo",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".txt": "text/plain",
  ".csv": "text/csv",
};

function getMimeType(filePath: string): string {
  const ext = path.extname(filePath).toLowerCase();
  return MIME_TYPES[ext] || "application/octet-stream";
}

export async function GET(
  request: NextRequest,
  { params }: { params: Promise<{ path: string[] }> },
) {
  if (!LOCAL_DATASET_ROOT) {
    return NextResponse.json(
      { error: "LOCAL_DATASET_ROOT is not configured" },
      { status: 500 },
    );
  }

  const { path: pathSegments } = await params;

  // The URL looks like: /api/local/{org}/{dataset}/resolve/main/{...rest}
  // We need to strip "resolve/main" and map to local filesystem
  const fullPath = pathSegments.join("/");
  const localPath = fullPath.replace(/\/resolve\/main\//, "/");

  // Resolve the absolute path and ensure it's within LOCAL_DATASET_ROOT
  const resolvedRoot = path.resolve(LOCAL_DATASET_ROOT);
  const resolvedFile = path.resolve(resolvedRoot, localPath);

  if (!resolvedFile.startsWith(resolvedRoot)) {
    return NextResponse.json(
      { error: "Access denied: path traversal detected" },
      { status: 403 },
    );
  }

  try {
    const fileStat = await stat(resolvedFile);

    if (!fileStat.isFile()) {
      return NextResponse.json({ error: "Not a file" }, { status: 404 });
    }

    const fileBuffer = await readFile(resolvedFile);
    const mimeType = getMimeType(resolvedFile);

    // For video files, support Range requests for proper playback
    const rangeHeader = request.headers.get("range");
    if (rangeHeader && mimeType.startsWith("video/")) {
      const match = rangeHeader.match(/bytes=(\d+)-(\d*)/);
      if (match) {
        const start = parseInt(match[1], 10);
        const end = match[2]
          ? parseInt(match[2], 10)
          : fileStat.size - 1;
        const chunk = fileBuffer.subarray(start, end + 1);

        return new NextResponse(chunk, {
          status: 206,
          headers: {
            "Content-Type": mimeType,
            "Content-Range": `bytes ${start}-${end}/${fileStat.size}`,
            "Content-Length": chunk.length.toString(),
            "Accept-Ranges": "bytes",
            "Access-Control-Allow-Origin": "*",
          },
        });
      }
    }

    return new NextResponse(fileBuffer, {
      status: 200,
      headers: {
        "Content-Type": mimeType,
        "Content-Length": fileStat.size.toString(),
        "Accept-Ranges": "bytes",
        "Access-Control-Allow-Origin": "*",
        "Cache-Control": "public, max-age=3600",
      },
    });
  } catch (error: unknown) {
    const errMsg = error instanceof Error ? error.message : "Unknown error";
    return NextResponse.json(
      { error: `File not found: ${localPath}`, details: errMsg },
      { status: 404 },
    );
  }
}
