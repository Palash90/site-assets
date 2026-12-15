# The writing process

The writing process involves simple steps. I have automated most of the processes, however some processes are still not working as expected. Hence, I have to keep all the writing process handy.

Follow this process for general blog writing process.

## Pre-requisite

1. If you are on desktop, use `VS Code` and clone the `site-assets` repository
1. Then in the `.git/hooks` directory, add a `pre-commit` file with just one line - `sh pre-commit.sh`
1. The majority of work is done in `pre-commit.sh`  file
1. If your are using mobile device, install `Acode` and `Termux`. On `Termux`, you should install `acodex-server`. Check online you will get to know how.
1. On `Acode` editor, install the `Acode Terminal` extension. This extension uses afore-mentioned `acodex-server`. This should be running in termux.

## The Writing process

1. Create a new folder under `blogs` folder in this repository with the name of the blog. This usually can serve the purpose of making the blog id as well. Then add your `markdown` file inside this directory.
2. Then add a JSON/JS object in `site-contents/js/drafts.js` (in the `drafts` array) and commit the changes.

```js
{
  id: "writing-process",
  title: "How to write a new blog",
  mdUrl: getCommon("cdn") + "/target/blogs/writing-process/README.md",
  publishDate: "Nov 08, 2021",
  contentType: "swe",
  draft: true
}
```

3. This will enable you to see the draft version on the website, which will be in this location of the site: `/content/:contentId`
4. If you are on PC, usually the `pre-commit` hook works. However, if you are on mobile devices like mobile or tab and using `Acode` and `Acode Terminal`, you should run `sh pre-commit.sh` from the root directory of this repository.
5. `data.json` and other static outputs are generated on the fly by the pre-commit pipeline (`pre-commit.sh`) — do not hand-edit `data.json`.
6. Once these steps are done, simply commit the changes and push to the repository. Then wait for the deployment to complete and check on the site. The blog should be available to you only. There will be no link on the main pages of the site.

## Adding images or other links

1. If you want to host images or any other file links on your markdown, there is a process to do that too.
2. If it is an internal link, simply use the relative path. For example, if I want to link to static file hosting page, a simple way to add this relative link is this - [Static File Hosting](/#/content/static-file-hosting)
3. If you want to add an image to your blog, it's a bit more involved
    1. First add the image to the blog directory.
    2. Then add a new key-value pair in the `variableMap` of `change-markdown.js` (repo root).
    3. Then use the `key` in the image tag of the `markdown`.
    4. During processing of the repo before commit, the `markdown` files will be changed to actual URL of the image.
    5. For example, I have added the following image with this variable `${`static-file-hosting-github-pages`}`. The image tag is this - `![Github Pages enabled](${`static-file-hosting-github-pages`} "Enable github pages")`
    ![Github Pages enabled](https://palash90.github.io/site-assets/blogs/static-file-hosting/github-pages-configuration.png "Enable github pages")
    6. Similarly you can add any files using variable mapping

## Publishing the draft

1. Once you are done with your edits and ready to serve the page to the world, remove the entry from `site-contents/js/drafts.js` and move it to `site-contents/js/techBlogs.js` or `site-contents/js/musicBlogs.js` as per the content type.
2. Do not hand-edit `data.json`; the pre-commit pipeline regenerates it.

## Scheduling a post (future date)

1. While moving the entry from `drafts.js` to `techBlogs.js` or `musicBlogs.js`, you can set the `publishDate` to a **future date** - the day you want the post to become visible. For example, `publishDate: "Nov 21, 2026"` schedules the post for that day.
2. A date-only `publishDate` releases at **4:00 PM IST** by default. To pick a different moment, include the time in the date, preferably as ISO with offset, e.g. `publishDate: "2026-11-18T16:00:00+05:30"`.
3. No extra field is needed. The pre-commit pipeline converts the date into the machine readable `sortBy` automatically, which is what the website checks.
4. The website hides future dated posts from all the blog lists (home page, series cards, standalone lists) on every page load, and the post appears on its own once the date arrives - no redeploy and no manual reveal is required.
5. Scheduled does not mean secret: the direct content link shows an amber notice - "This page will be available on \<date, time\>" - rendered in the reader's local timezone, so sharing the link early is harmless; readers simply see the notice.
6. This applies to `techBlogs.js` and `musicBlogs.js`. Drafts in `drafts.js` never need a future date - a draft is invisible until you move it out anyway.

## Changing the color scheme

You can change manythings through css but I won't recommend again changing every aspect of the website. Remember, your major requirement is not to make a beautified web app, your main requirement is to publish blogs. However, I have simplified the process of changing the color scheme for the website. You should be able to change the base colors in `site-contents/css/color-pallete.css`.

## Important Note

If there is any change in the process, please update here too. Also, this file should not be published. It should be in draft version always.