{
  description = "Real-ESRGAN upscaling extension for Gufo, pinned to one Gufo revision";
  inputs.gufo.url = "github:gufo-org/gufo/0d238d4f5fee49720d6be45c2c27795100922d5c";
  outputs = { self, gufo }: {
    packages.x86_64-linux.default = gufo.packages.x86_64-linux.default.override {
      extensions = [ self ];
    };
  };
}
