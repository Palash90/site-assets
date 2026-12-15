const fs = require("fs");
const path = require("path");

const commonPath = "https://palash90.github.io/site-assets/blogs/";

// Map of variables and their replacement values
const variableMap = {
  "setting-up-a-site-part-1-home-page":
    commonPath + "setting-up-a-site/home-page.png",
  "setting-up-a-site-part-1-blog-page":
    commonPath + "setting-up-a-site/blog-page.png",
  "setting-up-a-site-part-1-proj-page":
    commonPath + "setting-up-a-site/proj-page.png",
  "setting-up-a-site-part-1-about-page":
    commonPath + "setting-up-a-site/about-page.png",
  "static-file-hosting-github-pages":
    commonPath + "static-file-hosting/github-pages-configuration.png",
  "go-tut-1-go": commonPath + "go-tut/ex/1.go",
  "non-blocking-server-architecture":
    commonPath + "fearless-rust/non-blocking-server.jpg",
  "iron-learn-7-epoch-err":
    commonPath + "iron-learn/iron-learn-7-epoch-error.png",
  "iron-learn-8-math-chits":
    commonPath + "iron-learn/iron-learn-math-chits.png",
  "iron-learn-8-actual-plot": commonPath + "iron-learn/actual-plot.png",
  "iron-learn-9-original": commonPath + "iron-learn/iron-learn-9-original.png",
  "iron-learn-9-plot_FINAL_1024":
    commonPath + "iron-learn/iron-learn-9-plot_FINAL_1024.png",
  "iron-learn-9-plot_final":
    commonPath + "iron-learn/iron-learn-9-plot_final.png",
  "iron-learn-9-plot_static":
    commonPath + "iron-learn/iron-learn-9-plot_static.png",
  "iron-learn-10-output0": commonPath + "iron-learn/output0.png",
  "iron-learn-10-output803000":
    commonPath + "iron-learn/output803000.png",
  "iron-learn-10-timeline": commonPath + "iron-learn/timeline.gif",
  "iron-learn-10-512": commonPath + "iron-learn/output-512-reconstruction.png",
  "word-quiz-study-layout": commonPath + "/building-a-word-quiz/word-study-layout.png",
  "word-quiz-flawed-design": commonPath + "/building-a-word-quiz/flawed-design.png",
  "word-quiz-current-design": commonPath + "/building-a-word-quiz/current-design.png",
  "local-cloud-part-2-circuit": commonPath + "/building-cloud/circuit.png",
  "local-cloud-part-2-circuit-pi": commonPath + "/building-cloud/IMG20261010135822.jpg",
  "local-cloud-part-3-network-topology": commonPath + "/building-cloud/part3-topology.png",
  "local-cloud-part-6-split-horizon": commonPath + "/building-cloud/split_horizon.png",
  "linux-bangla-guide-p01-tux": commonPath + "linux-bangla-guide/p01-tux.png",
  "linux-bangla-guide-p03-walnut2-700x525": commonPath + "linux-bangla-guide/p03-walnut2-700x525.jpg",
  "linux-bangla-guide-p03-kd14": commonPath + "linux-bangla-guide/p03-kd14.jpg",
  "linux-bangla-guide-p03-dec_vt100_terminal": commonPath + "linux-bangla-guide/p03-dec_vt100_terminal.jpg",
  "linux-bangla-guide-p03-ibm_1620_model_1": commonPath + "linux-bangla-guide/p03-ibm_1620_model_1.jpg",
  "linux-bangla-guide-p03-untitled": commonPath + "linux-bangla-guide/p03-untitled.png",
  "linux-bangla-guide-p04-shot-1": commonPath + "linux-bangla-guide/p04-shot-1.png",
  "linux-bangla-guide-p04-shot-2": commonPath + "linux-bangla-guide/p04-shot-2.png",
  "linux-bangla-guide-p04-shot-3": commonPath + "linux-bangla-guide/p04-shot-3.png",
  "linux-bangla-guide-p04-shot-4": commonPath + "linux-bangla-guide/p04-shot-4.png",
  "linux-bangla-guide-p04-shot-5": commonPath + "linux-bangla-guide/p04-shot-5.png",
  "linux-bangla-guide-p04-shot-6": commonPath + "linux-bangla-guide/p04-shot-6.png",
  "linux-bangla-guide-p05-shot-1": commonPath + "linux-bangla-guide/p05-shot-1.png",
  "linux-bangla-guide-p06-shot-1": commonPath + "linux-bangla-guide/p06-shot-1.png",
  "linux-bangla-guide-p08-fs-layout": commonPath + "linux-bangla-guide/p08-fs-layout.png",
  "linux-bangla-guide-p08-inverted-tree": commonPath + "linux-bangla-guide/p08-inverted-tree.jpg",
  "linux-bangla-guide-p09-shot-1": commonPath + "linux-bangla-guide/p09-shot-1.png",
  "linux-bangla-guide-p10-shot-1": commonPath + "linux-bangla-guide/p10-shot-1.png",
  "linux-bangla-guide-p10-shot-2": commonPath + "linux-bangla-guide/p10-shot-2.png",
  "linux-bangla-guide-p12-shot-1": commonPath + "linux-bangla-guide/p12-shot-1.png",
  "linux-bangla-guide-p12-shot-2": commonPath + "linux-bangla-guide/p12-shot-2.png",
  "linux-bangla-guide-p12-shot-3": commonPath + "linux-bangla-guide/p12-shot-3.png",
  "linux-bangla-guide-p13-shot-1": commonPath + "linux-bangla-guide/p13-shot-1.png",
  "circle-fifths-step-1": commonPath + "circle-of-fifths-clock-trick/step1.png",
  "circle-fifths-step-2": commonPath + "circle-of-fifths-clock-trick/step2.png",
  "circle-fifths-step-3": commonPath + "circle-of-fifths-clock-trick/step3.png",
  "guitalele-g-major": commonPath + "guitalele-tabs/chords/g-major.png",
  "guitalele-d-major": commonPath + "guitalele-tabs/chords/d-major.png",
  "guitalele-a-major": commonPath + "guitalele-tabs/chords/a-major.png",
  "guitalele-a-minor": commonPath + "guitalele-tabs/chords/a-minor.png",
  "guitalele-d-minor": commonPath + "guitalele-tabs/chords/d-minor.png",
  "guitalele-g-minor": commonPath + "guitalele-tabs/chords/g-minor.png",
  "guitalele-f-major": commonPath + "guitalele-tabs/chords/f-major.png",
  "guitalele-c-major": commonPath + "guitalele-tabs/chords/c-major.png",
  "guitalele-e-minor": commonPath + "guitalele-tabs/chords/e-minor.png",
  "improvisation-strum-patterns": commonPath + "guitalele-improvisation-tweaks/02-strum-patterns.png",
  "improvisation-gsus2-lift": commonPath + "guitalele-improvisation-tweaks/03-gsus2-lift.png",
  "improvisation-gsus2-chord": commonPath + "guitalele-improvisation-tweaks/04-gsus2.png"
};

// Function to replace patterns in a file
const replaceVariablesInFile = (filePath) => {
  // Read the file content
  fs.readFile(filePath, "utf8", (err, data) => {
    if (err) {
      console.error(`Error reading file ${filePath}: ${err}`);
      return;
    }

    // Regex to match ${some_variable} or ${some_other_variable}
    let modifiedData = data;
    Object.keys(variableMap).forEach((key) => {
      const regex = new RegExp(`\\$\\{${key}\\}`, "g"); // Match ${some_variable}
      modifiedData = modifiedData.replace(regex, variableMap[key]);
    });

    var targetFilePath = "target/" + filePath;
    const dir = path.dirname(targetFilePath);
    fs.mkdirSync(dir, { recursive: true });

    // Write the modified data back to the file
    fs.writeFile(targetFilePath, modifiedData, "utf8", (err) => {
      if (err) {
        console.error(`Error writing file ${targetFilePath}: ${err}`);
      } else {
        console.log(`File updated: ${targetFilePath}`);
      }
    });
  });
};

// Function to recursively read the directory
const processDirectory = (dirPath) => {
  fs.readdir(dirPath, { withFileTypes: true }, (err, files) => {
    if (err) {
      console.error(`Error reading directory ${dirPath}: ${err}`);
      return;
    }

    files.forEach((file) => {
      const fullPath = path.join(dirPath, file.name);

      if (file.isDirectory()) {
        console.log("Process Directory", file.name);
        // Recursively process directories
        processDirectory(fullPath);
      } else {
        // Process file
        if (path.extname(file.name) === ".md" || path.extname(file.name) === ".json" || path.extname(file.name) === ".txt") {
          console.log("\tChanging", fullPath);
          replaceVariablesInFile(fullPath);
        }
      }
    });
  });
};

// Example: Start processing the directory
const directoryPath = "./blogs";
processDirectory(directoryPath);
