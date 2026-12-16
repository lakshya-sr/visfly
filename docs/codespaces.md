# Run Visfly in GitHub Codespaces

From the repository on GitHub, choose **Code → Codespaces → Create codespace**. The dev container installs Python dependencies, the imagery downloader, and the pinned ArduPlane SITL executable on x86-64. If you already have a codespace for this checkout, use **Codespaces: Rebuild Container** after updating the branch. [GitHub Codespaces dev containers](https://docs.github.com/en/codespaces/setting-up-your-project-for-codespaces/introduction-to-dev-containers)

After setup completes, run these commands in the Codespaces terminal.

```bash
source .venv/bin/activate
python -m control
```

Open **Visfly Mission Control** on port **8765** in the **Ports** tab, or use the HTTPS address printed by the app. Keep port visibility **Private**. On the first launch, choose **Workflows → Download Pune imagery**. When the download completes, go to **Mission setup**, select the provider, and click **Apply and open planner**. Choose a route and select **Start simulation**. The camera feed and 3D replay render in your local browser. [GitHub Codespaces port forwarding](https://docs.github.com/en/codespaces/developing-in-a-codespace/forwarding-ports-in-your-codespace)

Imagery is downloaded on demand. Run `bash .devcontainer/smoke-test.sh` after setup to check the bundled flight and run a Rascal mission with a camera frame and 3D replay. It uses bundled terrain and takes about a minute. The [Codespaces Linux workflow](../.github/workflows/codespaces.yml) runs these checks and the test suite in the dev container.

To run the benchmark suite, fetch both imagery providers and run `python -m visfly benchmark`.

```bash
python -m visfly fetch-map google
python -m unittest discover -v
```

Flight data and standalone replays are saved under `outputs/`. Open or download a replay from the Codespaces file explorer to view it on your machine. For route options and the headless CLI, see the [README](../README.md#flight-paths).
