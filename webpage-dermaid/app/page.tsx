'use client';

import { useState, useRef } from 'react';
import Image from 'next/image';
import { Upload, Sun, Moon, ScanEye, RefreshCw, AlertCircle } from 'lucide-react';

export default function Home() {
  const [theme, setTheme] = useState<'light' | 'dark'>('light');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [results, setResults] = useState<{ original: string; mask: string; overlay: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isMock, setIsMock] = useState(false);

  const fileInputRef = useRef<HTMLInputElement>(null);

  const toggleTheme = () => {
    const newTheme = theme === 'light' ? 'dark' : 'light';
    setTheme(newTheme);
    if (newTheme === 'dark') {
      document.documentElement.classList.add('dark');
    } else {
      document.documentElement.classList.remove('dark');
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setResults(null);
      setError(null);
    }
  };

  const handleUploadClick = () => {
    fileInputRef.current?.click();
  };

  const runSegmentation = async () => {
    if (!selectedFile) return;

    setIsLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const response = await fetch('http://localhost:5000/api/segment', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error(`Server error: ${response.statusText}`);
      }

      const data = await response.json();

      if (data.error) {
        throw new Error(data.error);
      }

      setResults({
        original: `data:image/png;base64,${data.original}`,
        mask: `data:image/png;base64,${data.mask}`,
        overlay: `data:image/png;base64,${data.overlay}`,
      });
      setIsMock(data.mock);

    } catch (err: any) {
      console.error(err);
      setError(err.message || "Failed to connect to the server.");
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className={`min-h-screen transition-colors duration-300 ${theme === 'dark' ? 'dark bg-zinc-950 text-white' : 'bg-zinc-50 text-zinc-900'}`}>
      <nav className="border-b border-zinc-200 dark:border-zinc-800 px-6 py-4 flex items-center justify-between bg-white/80 dark:bg-zinc-950/80 backdrop-blur-sm sticky top-0 z-50">
        <div className="flex items-center gap-2">
          <div className="bg-blue-600 p-2 rounded-lg">
            <ScanEye className="text-white w-6 h-6" />
          </div>
          <h1 className="text-xl font-bold tracking-tight">DermAid</h1>
        </div>
        <div className="flex items-center gap-4">
          <span className="text-sm text-zinc-500 dark:text-zinc-400 font-medium">Model: ViT-B/16</span>
          <button
            onClick={toggleTheme}
            className="p-2 rounded-full hover:bg-zinc-200 dark:hover:bg-zinc-800 transition-colors"
            aria-label="Toggle theme"
          >
            {theme === 'light' ? <Moon className="w-5 h-5" /> : <Sun className="w-5 h-5" />}
          </button>
        </div>
      </nav>

      <main className="container mx-auto max-w-5xl px-4 py-12">
        <div className="flex flex-col items-center justify-center text-center mb-12 space-y-4">
          <h2 className="text-4xl font-extrabold tracking-tight sm:text-5xl">
            AI-Powered <span className="text-blue-600">Skin Lesion</span> Segmentation
          </h2>
          <p className="max-w-2xl text-lg text-zinc-600 dark:text-zinc-400">
            Upload a dermoscopic image to detect and segment skin lesions with high precision using the PanDerm (ViT-B/16) model.
          </p>
        </div>

        {/* Upload Section */}
        <div className="mb-12">
          {!previewUrl ? (
            <div
              onClick={handleUploadClick}
              className="border-2 border-dashed border-zinc-300 dark:border-zinc-700 rounded-2xl p-12 flex flex-col items-center justify-center cursor-pointer hover:border-blue-500 hover:bg-blue-50/50 dark:hover:bg-blue-900/10 transition-all group"
            >
              <div className="bg-zinc-100 dark:bg-zinc-800 p-4 rounded-full mb-4 group-hover:scale-110 transition-transform">
                <Upload className="w-8 h-8 text-zinc-500 dark:text-zinc-400 group-hover:text-blue-600 dark:group-hover:text-blue-400" />
              </div>
              <p className="text-lg font-medium mb-1">Click to upload an image</p>
              <p className="text-sm text-zinc-500 dark:text-zinc-400">Supported formats: JPG, PNG, JPEG</p>
              <input
                type="file"
                ref={fileInputRef}
                onChange={handleFileChange}
                accept="image/*"
                className="hidden"
              />
            </div>
          ) : (
            <div className="flex flex-col items-center">
              <div className="relative rounded-2xl overflow-hidden shadow-lg border border-zinc-200 dark:border-zinc-800 max-w-md w-full">
                <img src={previewUrl} alt="Preview" className="w-full h-auto" />
                <button
                  onClick={() => {
                    setPreviewUrl(null);
                    setResults(null);
                    setSelectedFile(null);
                  }}
                  className="absolute top-2 right-2 bg-black/50 hover:bg-black/70 text-white p-1 rounded-full backdrop-blur-sm transition-colors"
                >
                  <RefreshCw className="w-4 h-4" />
                </button>
              </div>

              <div className="mt-8">
                <button
                  onClick={runSegmentation}
                  disabled={isLoading}
                  className={`
                    flex items-center gap-2 px-8 py-3 rounded-full text-lg font-semibold text-white shadow-lg shadow-blue-500/20
                    transition-all transform active:scale-95
                    ${isLoading
                      ? 'bg-zinc-400 cursor-not-allowed'
                      : 'bg-blue-600 hover:bg-blue-700 hover:shadow-blue-500/40'}
                  `}
                >
                  {isLoading ? (
                    <>
                      <RefreshCw className="w-5 h-5 animate-spin" />
                      Processing...
                    </>
                  ) : (
                    <>
                      <ScanEye className="w-5 h-5" />
                      Run Segmentation
                    </>
                  )}
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Error Message */}
        {error && (
          <div className="bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-800 text-red-700 dark:text-red-400 px-4 py-3 rounded-lg mb-8 flex items-center gap-2 max-w-2xl mx-auto">
            <AlertCircle className="w-5 h-5 flex-shrink-0" />
            <p>{error}</p>
          </div>
        )}

        {/* Results Section */}
        {results && (
          <div className="space-y-8 animate-in fade-in slide-in-from-bottom-4 duration-500">
            <div className="flex items-center gap-2 mb-6">
               <h3 className="text-2xl font-bold">Results</h3>
               {isMock && (
                 <span className="bg-yellow-100 dark:bg-yellow-900/30 text-yellow-800 dark:text-yellow-400 text-xs px-2 py-1 rounded-full font-medium border border-yellow-200 dark:border-yellow-700">
                   Mock Mode (Model Missing)
                 </span>
               )}
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              <div className="bg-white dark:bg-zinc-900 p-4 rounded-xl border border-zinc-200 dark:border-zinc-800 shadow-sm">
                <h4 className="font-semibold mb-3 text-zinc-700 dark:text-zinc-300">Original Image</h4>
                <div className="aspect-square relative rounded-lg overflow-hidden bg-zinc-100 dark:bg-zinc-800">
                   <img src={results.original} alt="Original" className="w-full h-full object-contain" />
                </div>
              </div>

              <div className="bg-white dark:bg-zinc-900 p-4 rounded-xl border border-zinc-200 dark:border-zinc-800 shadow-sm">
                <h4 className="font-semibold mb-3 text-zinc-700 dark:text-zinc-300">Segmentation Mask</h4>
                <div className="aspect-square relative rounded-lg overflow-hidden bg-zinc-100 dark:bg-zinc-800">
                   <img src={results.mask} alt="Mask" className="w-full h-full object-contain" />
                </div>
              </div>

              <div className="bg-white dark:bg-zinc-900 p-4 rounded-xl border border-zinc-200 dark:border-zinc-800 shadow-sm">
                <h4 className="font-semibold mb-3 text-zinc-700 dark:text-zinc-300">Lesion Overlay</h4>
                <div className="aspect-square relative rounded-lg overflow-hidden bg-zinc-100 dark:bg-zinc-800">
                   <img src={results.overlay} alt="Overlay" className="w-full h-full object-contain" />
                </div>
              </div>
            </div>
          </div>
        )}
      </main>

      <footer className="py-8 text-center text-sm text-zinc-500 dark:text-zinc-500">
        © {new Date().getFullYear()} DermAid. All rights reserved.
      </footer>
    </div>
  );
}
