import { mount } from "svelte";
import ChatShell from "./ChatShell.svelte";
import "./app.css";

mount(ChatShell, { target: document.getElementById("app")! });
